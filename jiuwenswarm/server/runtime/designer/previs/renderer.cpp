// C++17 storyboard previsualizer. Read numeric tracks on stdin, write raw RGB24 on stdout.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

struct Vec {
    double x, y, z;
    Vec operator+(Vec v) const { return {x+v.x,y+v.y,z+v.z}; }
    Vec operator-(Vec v) const { return {x-v.x,y-v.y,z-v.z}; }
    Vec operator*(double k) const { return {x*k,y*k,z*k}; }
};
double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Vec cross(Vec a, Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
Vec unit(Vec v) { return v*(1/std::sqrt(std::max(1e-12,dot(v,v)))); }
struct Key { double t; Vec pos, pose; };
struct Track {
    std::vector<Key> keys;
    Track() {
        int count;
        if (scanf("%d",&count)!=1 || count<2 || count>32) std::exit(2);
        for (int i=0; i<count; ++i) {
            Key k;
            if (scanf("%lf%lf%lf%lf%lf%lf%lf",&k.t,&k.pos.x,&k.pos.y,&k.pos.z,
                      &k.pose.x,&k.pose.y,&k.pose.z)!=7) std::exit(2);
            for (double v : {k.t,k.pos.x,k.pos.y,k.pos.z,k.pose.x,k.pose.y,k.pose.z})
                if (!std::isfinite(v) || std::abs(v)>720) std::exit(2);
            if ((i && k.t<=keys.back().t) || k.t<0 || k.t>1) std::exit(2);
            keys.push_back(k);
        }
        if (keys.front().t!=0 || keys.back().t!=1) std::exit(2);
    }
    Key sample(double t) const {
        for (size_t i=1; i<keys.size(); ++i) {
            auto a=keys[i-1], b=keys[i];
            if (t<=b.t) {
                double u=(t-a.t)/(b.t-a.t);
                return {t,a.pos+(b.pos-a.pos)*u,a.pose+(b.pose-a.pose)*u};
            }
        }
        return keys.back();
    }
};

struct Frame {
    int w,h;
    double f;
    Vec eye, right, up, forward;
    std::vector<unsigned char> rgb;
    std::vector<float> depth;

    Frame(int width,int height): w(width),h(height),f(.95*height),rgb(w*h*3),depth(w*h) {}
    void put(int i,double z,Vec color) {
        if (z<=.06 || depth[i]<=z) return;
        depth[i]=float(z);
        rgb[3*i]=static_cast<unsigned char>(color.x);
        rgb[3*i+1]=static_cast<unsigned char>(color.y);
        rgb[3*i+2]=static_cast<unsigned char>(color.z);
    }
    void start(Key cam) {
        eye=cam.pos;
        forward=unit(cam.pose-eye);
        right=unit(cross(forward,{0,1,0}));
        up=cross(right,forward);
        if (dot(right,right)<.99) std::exit(3);
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            int i=y*w+x;
            depth[i]=1e6;
            Vec ray=forward+right*((x-w*.5)/f)+up*((h*.5-y)/f);
            double z=ray.y<-.001 ? -eye.y/ray.y : 100;
            Vec p=eye+ray*z;
            bool grid=std::abs(p.x-std::round(p.x))<.013 || std::abs(p.z-std::round(p.z))<.013;
            if (z<40) put(i,z,Vec{176,183,190}*(grid?.81:1));
            else put(i,1000,{218,225,231});
        }
    }
    // Project a spherical splat, retaining the front surface for occlusion.
    void ball(Vec p,double radius,Vec color) {
        Vec v=p-eye;
        double z=dot(v,forward);
        if (z<=.06) return;
        double cx=w*.5+f*dot(v,right)/z, cy=h*.5-f*dot(v,up)/z, r=f*radius/z;
        for (int y=std::max(0,int(cy-r)); y<=std::min(h-1,int(cy+r)); ++y)
            for (int x=std::max(0,int(cx-r)); x<=std::min(w-1,int(cx+r)); ++x) {
                double a=(x-cx)/r,b=(y-cy)/r,d=1-a*a-b*b;
                if (d<0) continue;
                double c=std::sqrt(d);
                put(y*w+x,z-radius*c,color*(.56+.44*std::max(0.,.8*c-.36*a-.44*b)));
            }
    }
    void limb(Vec a,Vec b,double r,Vec color) {
        int n=1+int(std::sqrt(dot(a-b,a-b))/(.56*r));
        for (int i=0; i<=n; ++i) ball(a+(b-a)*(double(i)/n),r,color);
    }
    void actor(Key k,double scale,Vec color,double stride,double lift) {
        double angle=k.pose.x*.01745329252;
        Vec face{std::sin(angle),0,std::cos(angle)}, side{face.z,0,-face.x}, vertical{0,1,0};
        auto point=[&](double x,double y,double z=0.) {
            return k.pos+(side*x+vertical*y+face*z)*scale;
        };
        limb(point(0,.89),point(0,1.29),.19*scale,color);
        ball(point(0,1.6),.156*scale,color);
        ball(point(0,1.59,.15),.043*scale,color*.52);
        for (int s : {-1,1}) {
            Vec hip=point(.1*s,.88), knee=point(.1*s,.49,.07+.14*s*stride);
            Vec foot=point(.1*s,.083+.14*std::max(0.,s*lift),.31*s*stride);
            limb(hip,knee,.095*scale,color*.76);
            limb(knee,foot,.076*scale,color*.76);
            limb(foot,foot+face*(.13*scale),.073*scale,color*.55);
            double reach=(s<0?k.pose.y:k.pose.z)*.01745329252-.32*s*stride;
            Vec shoulder=point(.231*s,1.31);
            Vec elbow=shoulder+(face*std::sin(reach)-vertical*std::cos(reach))*(.32*scale);
            Vec hand=elbow+(face*std::sin(reach+.18)-vertical*std::cos(reach+.18))*(.32*scale);
            limb(shoulder,elbow,.071*scale,color);
            limb(elbow,hand,.061*scale,color);
            ball(hand,.074*scale,color*.82);
        }
    }
};

struct Object { int id; double size; Track track; double distance=0; };
int main() {
#ifdef _WIN32
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    int w,h,frames,n;
    if (scanf("%d%d%d%d",&w,&h,&frames,&n)!=4 || w<1 || h<1 || w>1280 || h>1280 ||
        frames<1 || frames>1440 || n<0 || n>32) return 2;
    Frame frame(w,h);
    Track camera;
    std::vector<Object> objects;
    for (int i=0; i<n; ++i) {
        int id;
        double scale;
        if (scanf("%d%lf",&id,&scale)!=2 || !(scale>=.02 && scale<=3)) return 2;
        objects.push_back({id,scale,Track{}});
    }
    for (int j=0; j<frames; ++j) {
        double t=double(j)/std::max(1,frames-1);
        frame.start(camera.sample(t));
        for (auto &o: objects) {
            Key k=o.track.sample(t);
            Vec color{double(65+(o.id&127)),double(65+((o.id>>8)&127)),double(65+((o.id>>16)&127))};
            if (o.id<0) frame.ball(k.pos,o.size,color);
            else {
                Vec step=k.pos-o.track.sample(j?double(j-1)/(frames-1):0).pos;
                double travel=std::hypot(step.x,step.z)/o.size;
                o.distance+=travel;
                double speed=std::min(1.,travel*24);
                frame.actor(k,o.size,color,speed*std::sin(o.distance*4.7),speed*std::cos(o.distance*4.7));
            }
        }
        if (fwrite(frame.rgb.data(),1,frame.rgb.size(),stdout)!=frame.rgb.size()) return 4;
    }
    return 0;
}
