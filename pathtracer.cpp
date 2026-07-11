#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <atomic>
#include <random>
#include <memory>
#include <algorithm>

struct V3 {
    double x=0,y=0,z=0;
    V3() {}
    V3(double x_,double y_,double z_):x(x_),y(y_),z(z_){}
    V3 operator-() const { return {-x,-y,-z}; }
    V3& operator+=(const V3&o){ x+=o.x;y+=o.y;z+=o.z; return *this; }
    V3& operator*=(double t){ x*=t;y*=t;z*=t; return *this; }
    double len2() const { return x*x+y*y+z*z; }
    double len() const { return std::sqrt(len2()); }
};

inline V3 operator+(V3 a, const V3&b){ return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline V3 operator-(V3 a, const V3&b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline V3 operator*(V3 a, const V3&b){ return {a.x*b.x,a.y*b.y,a.z*b.z}; }
inline V3 operator*(double t, V3 a){ return {a.x*t,a.y*t,a.z*t}; }
inline V3 operator*(V3 a, double t){ return t*a; }
inline V3 operator/(V3 a, double t){ return a*(1.0/t); }
inline double dot(const V3&a,const V3&b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
inline V3 cross(const V3&a,const V3&b){
    return { a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x };
}
inline V3 unit(const V3&a){ return a/a.len(); }

constexpr double PI = 3.14159265358979323846;

inline double clampd(double x, double lo, double hi){
    return x < lo ? lo : (x > hi ? hi : x);
}

thread_local std::mt19937 rng(std::random_device{}());
inline double rd(){ return std::uniform_real_distribution<double>(0.0,1.0)(rng); }
inline double rd(double lo,double hi){ return lo + (hi-lo)*rd(); }

V3 randInSphere(){
    while(true){
        V3 p(rd(-1,1),rd(-1,1),rd(-1,1));
        if(p.len2() < 1.0) return p;
    }
}
V3 randUnit(){ return unit(randInSphere()); }
V3 randInDisk(){
    while(true){
        V3 p(rd(-1,1),rd(-1,1),0);
        if(p.len2() < 1.0) return p;
    }
}
V3 reflect(const V3&v,const V3&n){ return v - 2*dot(v,n)*n; }
V3 refract(const V3&uv,const V3&n,double etaRatio){
    double cosTheta = std::fmin(dot(-uv,n),1.0);
    V3 rOutPerp = etaRatio*(uv+cosTheta*n);
    V3 rOutPar = -std::sqrt(std::fabs(1.0-rOutPerp.len2()))*n;
    return rOutPerp+rOutPar;
}

struct Ray { V3 o,d; V3 at(double t) const { return o+t*d; } };

struct AABB {
    V3 lo,hi;
    bool hit(const Ray&r, double tmin, double tmax) const {
        for(int a=0;a<3;a++){
            double origin = a==0?r.o.x:a==1?r.o.y:r.o.z;
            double dir    = a==0?r.d.x:a==1?r.d.y:r.d.z;
            double bmin   = a==0?lo.x:a==1?lo.y:lo.z;
            double bmax   = a==0?hi.x:a==1?hi.y:hi.z;
            double invD = 1.0/dir;
            double t0 = (bmin-origin)*invD;
            double t1 = (bmax-origin)*invD;
            if(invD < 0.0) std::swap(t0,t1);
            tmin = t0 > tmin ? t0 : tmin;
            tmax = t1 < tmax ? t1 : tmax;
            if(tmax <= tmin) return false;
        }
        return true;
    }
};
AABB merge(const AABB&a,const AABB&b){
    return { V3(std::fmin(a.lo.x,b.lo.x),std::fmin(a.lo.y,b.lo.y),std::fmin(a.lo.z,b.lo.z)),
             V3(std::fmax(a.hi.x,b.hi.x),std::fmax(a.hi.y,b.hi.y),std::fmax(a.hi.z,b.hi.z)) };
}

struct Material;

struct Hit {
    V3 p, n;
    double t;
    bool front;
    std::shared_ptr<Material> mat;
    void setNormal(const Ray&r, const V3& outward){
        front = dot(r.d,outward) < 0;
        n = front ? outward : -outward;
    }
};

struct Material {
    virtual bool scatter(const Ray& rin, const Hit& h, V3& atten, Ray& scattered) const = 0;
    virtual ~Material() = default;
};

struct Lambertian : Material {
    V3 albedo;
    Lambertian(V3 a):albedo(a){}
    bool scatter(const Ray&, const Hit& h, V3& atten, Ray& scattered) const override {
        V3 dir = h.n + randUnit();
        if(std::fabs(dir.x)<1e-8 && std::fabs(dir.y)<1e-8 && std::fabs(dir.z)<1e-8) dir = h.n;
        scattered = {h.p, dir};
        atten = albedo;
        return true;
    }
};

struct Metal : Material {
    V3 albedo; double fuzz;
    Metal(V3 a, double f):albedo(a),fuzz(f<1?f:1){}
    bool scatter(const Ray& rin, const Hit& h, V3& atten, Ray& scattered) const override {
        V3 r = reflect(unit(rin.d), h.n);
        scattered = {h.p, r + fuzz*randInSphere()};
        atten = albedo;
        return dot(scattered.d, h.n) > 0;
    }
};

struct Glass : Material {
    double ior;
    Glass(double i):ior(i){}
    static double schlick(double cos, double ref){
        double r0 = (1-ref)/(1+ref); r0=r0*r0;
        return r0 + (1-r0)*std::pow(1-cos,5);
    }
    bool scatter(const Ray& rin, const Hit& h, V3& atten, Ray& scattered) const override {
        atten = {1,1,1};
        double ratio = h.front ? 1.0/ior : ior;
        V3 dir = unit(rin.d);
        double cosT = std::fmin(dot(-dir,h.n),1.0);
        double sinT = std::sqrt(1.0-cosT*cosT);
        bool cannotRefract = ratio*sinT > 1.0;
        V3 out;
        if(cannotRefract || schlick(cosT,ratio) > rd())
            out = reflect(dir,h.n);
        else
            out = refract(dir,h.n,ratio);
        scattered = {h.p, out};
        return true;
    }
};

struct Hittable {
    virtual bool hit(const Ray& r, double tmin, double tmax, Hit& rec) const = 0;
    virtual AABB box() const = 0;
    virtual ~Hittable() = default;
};

struct Sphere : Hittable {
    V3 c; double r; std::shared_ptr<Material> mat;
    Sphere(V3 c_, double r_, std::shared_ptr<Material> m):c(c_),r(r_),mat(m){}
    bool hit(const Ray& ray, double tmin, double tmax, Hit& rec) const override {
        V3 oc = ray.o - c;
        double a = ray.d.len2();
        double half_b = dot(oc,ray.d);
        double cc = oc.len2() - r*r;
        double disc = half_b*half_b - a*cc;
        if(disc < 0) return false;
        double sq = std::sqrt(disc);
        double root = (-half_b - sq)/a;
        if(root < tmin || root > tmax){
            root = (-half_b + sq)/a;
            if(root < tmin || root > tmax) return false;
        }
        rec.t = root;
        rec.p = ray.at(root);
        V3 outward = (rec.p - c)/r;
        rec.setNormal(ray, outward);
        rec.mat = mat;
        return true;
    }
    AABB box() const override {
        return { c - V3(r,r,r), c + V3(r,r,r) };
    }
};

struct BVH : Hittable {
    std::shared_ptr<Hittable> left, right;
    AABB bbox;

    BVH(std::vector<std::shared_ptr<Hittable>>& objs, size_t start, size_t end){
        int axis = rng() % 3;
        auto cmp = [axis](const std::shared_ptr<Hittable>&a, const std::shared_ptr<Hittable>&b){
            AABB ba=a->box(), bb=b->box();
            double av = axis==0?ba.lo.x:axis==1?ba.lo.y:ba.lo.z;
            double bv = axis==0?bb.lo.x:axis==1?bb.lo.y:bb.lo.z;
            return av < bv;
        };
        size_t n = end-start;
        if(n==1){
            left = right = objs[start];
        } else if(n==2){
            if(cmp(objs[start],objs[start+1])){ left=objs[start]; right=objs[start+1]; }
            else { left=objs[start+1]; right=objs[start]; }
        } else {
            std::sort(objs.begin()+start, objs.begin()+end, cmp);
            size_t mid = start + n/2;
            left = std::make_shared<BVH>(objs, start, mid);
            right = std::make_shared<BVH>(objs, mid, end);
        }
        bbox = merge(left->box(), right->box());
    }

    bool hit(const Ray& r, double tmin, double tmax, Hit& rec) const override {
        if(!bbox.hit(r,tmin,tmax)) return false;
        bool hl = left->hit(r,tmin,tmax,rec);
        bool hr = right->hit(r,tmin, hl?rec.t:tmax, rec);
        return hl || hr;
    }
    AABB box() const override { return bbox; }
};

V3 skyColor(const Ray& r){
    V3 d = unit(r.d);
    double t = 0.5*(d.y+1.0);
    return (1.0-t)*V3(1,1,1) + t*V3(0.5,0.7,1.0);
}

V3 rayColor(const Ray& r, const Hittable& world, int depth){
    if(depth <= 0) return {0,0,0};
    Hit h;
    if(world.hit(r, 0.001, 1e9, h)){
        Ray scattered; V3 atten;
        if(h.mat->scatter(r,h,atten,scattered))
            return atten * rayColor(scattered, world, depth-1);
        return {0,0,0};
    }
    return skyColor(r);
}

struct Camera {
    V3 origin, lowerLeft, horiz, vert, u,v,w;
    double lensRadius;
    Camera(V3 lookfrom, V3 lookat, V3 vup, double vfov, double aspect, double aperture, double focusDist){
        double theta = vfov*PI/180.0;
        double h = std::tan(theta/2);
        double vh = 2.0*h;
        double vw = aspect*vh;
        w = unit(lookfrom-lookat);
        u = unit(cross(vup,w));
        v = cross(w,u);
        origin = lookfrom;
        horiz = focusDist*vw*u;
        vert = focusDist*vh*v;
        lowerLeft = origin - horiz/2 - vert/2 - focusDist*w;
        lensRadius = aperture/2;
    }
    Ray get(double s, double t) const {
        V3 rd = lensRadius*randInDisk();
        V3 offset = u*rd.x + v*rd.y;
        return { origin+offset, lowerLeft + s*horiz + t*vert - origin - offset };
    }
};

std::shared_ptr<Hittable> buildScene(){
    std::vector<std::shared_ptr<Hittable>> objs;
    objs.push_back(std::make_shared<Sphere>(V3(0,-1000,0), 1000, std::make_shared<Lambertian>(V3(0.5,0.5,0.5))));

    for(int a=-11;a<11;a++){
        for(int b=-11;b<11;b++){
            double choose = rd();
            V3 center(a+0.9*rd(), 0.2, b+0.9*rd());
            if((center-V3(4,0.2,0)).len() <= 0.9) continue;
            std::shared_ptr<Material> mat;
            if(choose < 0.8){
                V3 albedo = V3(rd()*rd(), rd()*rd(), rd()*rd());
                mat = std::make_shared<Lambertian>(albedo);
            } else if(choose < 0.95){
                V3 albedo(rd(0.5,1), rd(0.5,1), rd(0.5,1));
                mat = std::make_shared<Metal>(albedo, rd(0,0.5));
            } else {
                mat = std::make_shared<Glass>(1.5);
            }
            objs.push_back(std::make_shared<Sphere>(center, 0.2, mat));
        }
    }

    objs.push_back(std::make_shared<Sphere>(V3(0,1,0), 1.0, std::make_shared<Glass>(1.5)));
    objs.push_back(std::make_shared<Sphere>(V3(-4,1,0), 1.0, std::make_shared<Lambertian>(V3(0.4,0.2,0.1))));
    objs.push_back(std::make_shared<Sphere>(V3(4,1,0), 1.0, std::make_shared<Metal>(V3(0.7,0.6,0.5), 0.0)));

    return std::make_shared<BVH>(objs, 0, objs.size());
}

int main(int argc, char** argv){
    int imgW = 800;
    double aspect = 16.0/9.0;
    int samples = 100;
    int maxDepth = 20;

    if(argc > 1) imgW = std::atoi(argv[1]);
    if(argc > 2) samples = std::atoi(argv[2]);

    int imgH = static_cast<int>(imgW/aspect);

    auto world = buildScene();

    V3 lookfrom(13,2,3), lookat(0,0,0), vup(0,1,0);
    Camera cam(lookfrom, lookat, vup, 20, aspect, 0.1, 10.0);

    std::vector<V3> fb(imgW*imgH);
    std::atomic<int> rowsDone{0};

    unsigned nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;

    auto renderRows = [&](int y0, int y1){
        for(int j=y0; j<y1; j++){
            for(int i=0; i<imgW; i++){
                V3 col(0,0,0);
                for(int s=0; s<samples; s++){
                    double u = (i + rd())/(imgW-1);
                    double v = (j + rd())/(imgH-1);
                    Ray r = cam.get(u,v);
                    col += rayColor(r, *world, maxDepth);
                }
                col = col / static_cast<double>(samples);
                fb[j*imgW+i] = col;
            }
            rowsDone++;
            fprintf(stderr, "\rrows %d/%d", rowsDone.load(), imgH);
            fflush(stderr);
        }
    };

    int chunk = (imgH + nThreads - 1) / nThreads;
    for(unsigned t=0; t<nThreads; t++){
        int y0 = t*chunk;
        int y1 = std::min(imgH, y0+chunk);
        if(y0 >= y1) continue;
        pool.emplace_back(renderRows, y0, y1);
    }
    for(auto& th : pool) th.join();
    fprintf(stderr, "\n");

    printf("P3\n%d %d\n255\n", imgW, imgH);
    for(int j=imgH-1; j>=0; j--){
        for(int i=0; i<imgW; i++){
            V3 c = fb[j*imgW+i];
            double r = std::sqrt(c.x), g = std::sqrt(c.y), b = std::sqrt(c.z);
            int ir = static_cast<int>(256*clampd(r,0.0,0.999));
            int ig = static_cast<int>(256*clampd(g,0.0,0.999));
            int ib = static_cast<int>(256*clampd(b,0.0,0.999));
            printf("%d %d %d\n", ir, ig, ib);
        }
    }
    return 0;
}