// C++17 CPU kernels. Inputs are row-major float64 arrays.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <thread>
#include <stdexcept>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
void require(bool ok) { if (!ok) throw std::invalid_argument("invalid desk input"); }

// Columns of shocks: stock normal, orthogonal normal, jump count, jump normal.
Array evolve(Array shocks, std::string model, int workers) {
    require(shocks.ndim()==3 && shocks.shape(2)==4 && workers>0 && workers<=64);
    require(model=="GBM" || model=="Merton" || model=="Heston");
    const int n=shocks.shape(0), steps=shocks.shape(1);
    require(n>0 && steps>0);
    Array out({n,steps+1,2});
    auto z=shocks.unchecked<3>();
    auto y=out.mutable_unchecked<3>();
    const bool jump=model=="Merton", heston=model=="Heston";
    const double dt=1./250, rho=-.7, compensator=8*std::expm1(-.02+.0008);
    auto run=[&](int first,int end) {
        for(int i=first;i<end;i++) {
            double s=100, v=jump?.024:.04;
            y(i,0,0)=s; y(i,0,1)=.2;
            for(int j=0;j<steps;j++) {
                double a=std::max(0.,v), w=std::sqrt(a*dt);
                double r=w*z(i,j,0)-.5*a*dt;
                if(jump) {
                    double m=z(i,j,2);
                    r+=-.02*m+.04*std::sqrt(m)*z(i,j,3)-compensator*dt;
                }
                if(heston) v+=4*(.04-a)*dt+.45*w*(rho*z(i,j,0)+std::sqrt(1-rho*rho)*z(i,j,1));
                s*=std::exp(r);
                y(i,j+1,0)=s;
                y(i,j+1,1)=heston?std::sqrt(std::max(0.,v)):.2;
            }
        }
    };
    if(jump) for(int i=0;i<n;i++) for(int j=0;j<steps;j++)
        require(z(i,j,2)>=0 && std::floor(z(i,j,2))==z(i,j,2));
    {
        py::gil_scoped_release release;
        std::vector<std::thread> pool;
        try {
            for(int i=1;i<workers;i++) pool.emplace_back(run,n*i/workers,n*(i+1)/workers);
            run(0,n/workers);
        } catch (...) { for(auto& t:pool) t.join(); throw; }
        for(auto& t:pool) t.join();
    }
    return out;
}

// Zero rates. Side is +1 for calls, -1 for puts. Vega per unit volatility.
Array greeks(Array inputs) {
    require(inputs.ndim()==2 && inputs.shape(1)==5);
    int n=inputs.shape(0);
    Array result({n,4});
    auto x=inputs.unchecked<2>(); auto y=result.mutable_unchecked<2>();
    auto cdf=[](double a){return .5*std::erfc(-a/std::sqrt(2.));};
    for(int i=0;i<n;i++) {
        double s=x(i,0), k=x(i,1), t=x(i,2), v=x(i,3), sign=x(i,4);
        require(s>0 && k>0 && t>0 && v>0 && std::abs(sign)==1);
        double w=v*std::sqrt(t), d=std::log(s/k)/w+.5*w;
        double phi=std::exp(-.5*d*d)/std::sqrt(2*std::acos(-1.));
        y(i,0)=sign*(s*cdf(sign*d)-k*cdf(sign*(d-w)));
        y(i,1)=sign*cdf(sign*d);
        y(i,2)=phi/(s*w); y(i,3)=s*phi*std::sqrt(t);
    }
    return result;
}

struct Order { int id; double qty; };
struct Book {
    // Negative bid keys sort highest bids first. Prices in integer ticks.
    using Side=std::map<int,std::deque<Order>>;
    Side bids,asks;
    int seq=0;
    using Fill=std::tuple<int,int,double>;
    std::tuple<int,double,std::vector<Fill>> submit(bool buy,double qty,int price,bool ioc) {
        require(qty>0 && std::isfinite(qty) && price>=0 && (price>0 || ioc));
        int id=++seq;
        auto& opp=buy?asks:bids;
        std::vector<Fill> fills;
        while(qty>0 && !opp.empty()) {
            auto it=opp.begin(); int p=std::abs(it->first);
            if(price && (buy?p>price:p<price)) break;
            auto& q=it->second; auto& head=q.front();
            double size=std::min(qty,head.qty);
            fills.emplace_back(head.id,p,size);
            qty-=size; head.qty-=size;
            if(head.qty==0) q.pop_front();
            if(q.empty()) opp.erase(it);
        }
        if(!ioc && qty>0) (buy?bids:asks)[buy?-price:price].push_back({id,qty});
        return {id,qty,fills};
    }
    bool cancel(int id) {
        for(auto side:{&bids,&asks}) for(auto it=side->begin();it!=side->end();++it) {
            auto& q=it->second;
            for(auto p=q.begin();p!=q.end();++p) if(p->id==id) {
                q.erase(p); if(q.empty()) side->erase(it); return true;
            }
        }
        return false;
    }
};

PYBIND11_MODULE(_native,m) {
    m.def("evolve",&evolve);
    m.def("greeks",&greeks);
    py::class_<Book>(m,"Book").def(py::init<>()).def("submit",&Book::submit,
        py::arg("buy"),py::arg("quantity"),py::arg("ticks")=0,py::arg("ioc")=true)
        .def("cancel",&Book::cancel);
}
