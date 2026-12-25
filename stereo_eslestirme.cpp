#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace cv;
using namespace std;

constexpr int D = 32, R = 3; // d=0..31, 7x7 blok
using Metric = double (*)(const Mat&, const Mat&, int, int, int, int);
using Clock = chrono::steady_clock;

// Butun maliyetler kucuk deger daha iyi olacak sekilde tanimlanir.
double sad(const Mat& L,const Mat& B,int y,int x,int d,int r) {
    double s=0;
    for(int j=-r;j<=r;++j)
        for(int i=-r;i<=r;++i)
            s+=abs(int(L.at<uchar>(y+j,x+i))-int(B.at<uchar>(y+j,x+i-d)));
    return s/((2*r+1)*(2*r+1));
}
double ssd(const Mat& L,const Mat& B,int y,int x,int d,int r) {
    double s=0;
    for(int j=-r;j<=r;++j)
        for(int i=-r;i<=r;++i) {
            double e=int(L.at<uchar>(y+j,x+i))-int(B.at<uchar>(y+j,x+i-d));
            s+=e*e;
        }
    return s/((2*r+1)*(2*r+1));
}
double zncc(const Mat& L,const Mat& B,int y,int x,int d,int r) {
    double a=0,b=0,aa=0,bb=0,ab=0;
    int n=(2*r+1)*(2*r+1);
    for(int j=-r;j<=r;++j)
        for(int i=-r;i<=r;++i) {
            double u=L.at<uchar>(y+j,x+i),v=B.at<uchar>(y+j,x+i-d);
            a+=u; b+=v; aa+=u*u; bb+=v*v; ab+=u*v;
        }
    double va=aa-a*a/n, vb=bb-b*b/n;
    if(va<=1e-9 || vb<=1e-9) return 3.0; // tanimsiz korelasyon
    return 1-clamp((ab-a*b/n)/sqrt(va*vb),-1.0,1.0);
}

// StereoBM kullanmadan tam arama; her pikselde en kucuk maliyet.
Mat blockMatch(const Mat& L,const Mat& B,Metric cost) {
    Mat disp(L.size(),CV_32F,Scalar(-1));
    for(int y=R;y<L.rows-R;++y)
        for(int x=R+D-1;x<L.cols-R;++x) {
            double best=numeric_limits<double>::infinity(); int k=-1;
            for(int d=0;d<D;++d) {
                double c=cost(L,B,y,x,d,R);
                if(c<best) {best=c;k=d;}
            }
            if(cost==zncc && best>2.0) k=-1;
            disp.at<float>(y,x)=float(k);
        }
    return disp;
}

// Yari kuresel blok eslestirme: 8 yonlu dinamik programlama.
// C(p,d) = 7x7 ortalama SAD. P1: +/-1, P2: daha buyuk degisim.
Mat semiGlobal(const Mat& L,const Mat& B,float P1,float P2) {
    int x0=R+D-1, x1=L.cols-R, y0=R, y1=L.rows-R;
    int w=x1-x0,h=y1-y0;
    size_t n=size_t(w)*h*D;
    vector<float> C(n),S(n,0),path(n);
    auto id=[&](int x,int y,int d=0) {
        return (size_t(y-y0)*w+(x-x0))*D+d;
    };
    for(int y=y0;y<y1;++y)
        for(int x=x0;x<x1;++x)
            for(int d=0;d<D;++d) C[id(x,y,d)]=float(sad(L,B,y,x,d,R));
    const array<array<int,2>,8> dirs={{{1,0},{-1,0},{0,1},{0,-1},
                                      {1,1},{-1,-1},{1,-1},{-1,1}}};
    for(auto dir:dirs) {
        int dx=dir[0],dy=dir[1];
        int ys=dy<0?y1-1:y0, ye=dy<0?y0-1:y1, yi=dy<0?-1:1;
        int xs=dx<0?x1-1:x0, xe=dx<0?x0-1:x1, xi=dx<0?-1:1;
        for(int y=ys;y!=ye;y+=yi)
            for(int x=xs;x!=xe;x+=xi) {
                size_t here=id(x,y);
                int px=x-dx,py=y-dy;
                if(px<x0 || px>=x1 || py<y0 || py>=y1) {
                    for(int d=0;d<D;++d) path[here+d]=C[here+d];
                } else {
                    size_t prev=id(px,py);
                    float m=*min_element(path.begin()+prev,path.begin()+prev+D);
                    for(int d=0;d<D;++d) {
                        float v=min(path[prev+d],m+P2);
                        if(d>0) v=min(v,path[prev+d-1]+P1);
                        if(d+1<D) v=min(v,path[prev+d+1]+P1);
                        path[here+d]=C[here+d]+v-m;
                    }
                }
                for(int d=0;d<D;++d) S[here+d]+=path[here+d];
            }
    }
    Mat disp(L.size(),CV_32F,Scalar(-1));
    for(int y=y0;y<y1;++y)
        for(int x=x0;x<x1;++x) {
            auto first=S.begin()+id(x,y);
            disp.at<float>(y,x)=float(min_element(first,first+D)-first);
        }
    return disp;
}

// Renkler sabit 0..31 px araliginda; gecersiz piksel siyah.
// 16 bit PNG: gecerli kod = round(16*d)+1, gecersiz = 0.
void saveMap(const string& name,const Mat& d) {
    Mat gray(d.size(),CV_8U,Scalar(0)), raw(d.size(),CV_16U,Scalar(0));
    Mat mask(d.size(),CV_8U,Scalar(0));
    for(int y=0;y<d.rows;++y)
        for(int x=0;x<d.cols;++x) {
            float v=d.at<float>(y,x);
            if(v>=0 && v<D) {
                mask.at<uchar>(y,x)=255;
                gray.at<uchar>(y,x)=saturate_cast<uchar>(v*255/(D-1));
                raw.at<uint16_t>(y,x)=uint16_t(lround(v*16)+1);
            }
        }
    Mat color;
    applyColorMap(gray,color,COLORMAP_TURBO);
    color.setTo(Scalar(0,0,0),mask==0);
    if(!imwrite("sonuclar/"+name+".png",color) ||
       !imwrite("sonuclar/"+name+"_raw.png",raw))
        throw runtime_error("Harita kaydedilemedi.");
}

// Yalniz ortak ROI'de gecerli oran ve yatay komsu farki.
void statistics(const string& name,const Mat& d,double ms,ofstream& csv) {
    long valid=0,count=0,pairs=0; double delta=0;
    vector<float> values;
    for(int y=R;y<d.rows-R;++y)
        for(int x=R+D-1;x<d.cols-R;++x) {
            ++count; float a=d.at<float>(y,x);
            if(a<0 || a>=D) continue;
            ++valid; values.push_back(a);
            if(x+1<d.cols-R) {
                float b=d.at<float>(y,x+1);
                if(b>=0 && b<D) {delta+=abs(a-b);++pairs;}
            }
        }
    if(!valid || !pairs) throw runtime_error("Gecerli sonuc yok.");
    sort(values.begin(),values.end());
    double median=(values[(valid-1)/2]+values[valid/2])/2.0;
    csv<<name<<','<<ms<<','<<100.0*valid/count<<','<<median
       <<','<<delta/pairs<<'\n';
}

int main(int argc,char** argv) {
    try {
        string left=argc>1?argv[1]:"scene1.row3.col1.ppm";
        string right=argc>2?argv[2]:"scene1.row3.col3.ppm";
        Mat L=imread(left,IMREAD_GRAYSCALE), B=imread(right,IMREAD_GRAYSCALE);
        if(L.empty() || B.empty() || L.size()!=B.size() ||
           L.cols<D+2*R || L.rows<=2*R)
            throw runtime_error("Girdi yok, boyutlar farkli veya cok kucuk.");
        filesystem::create_directories("sonuclar");
        ofstream csv("sonuclar/olcumler.csv");
        csv<<"yontem,ms,gecerli_yuzde,medyan_px,komsu_farki_px\n";
        csv<<fixed<<setprecision(4);
        auto run=[&](const string& name,auto algorithm) {
            auto start=Clock::now();
            Mat d=algorithm();
            double ms=chrono::duration<double,milli>(Clock::now()-start).count();
            saveMap(name,d); statistics(name,d,ms,csv); return d;
        };
        auto bm=StereoBM::create(D,7);
        bm->setTextureThreshold(10); bm->setUniquenessRatio(10);
        bm->setSpeckleWindowSize(50); bm->setSpeckleRange(2);
        bm->setDisp12MaxDiff(1);
        auto sgbm=StereoSGBM::create(0,D,7,8*49,32*49,1,31,8,50,2,
                                     StereoSGBM::MODE_SGBM);
        auto convert=[&](auto matcher) {
            Mat fixedPoint,real;
            matcher->compute(L,B,fixedPoint);
            fixedPoint.convertTo(real,CV_32F,1.0/16);
            return real;
        };
        run("StereoBM",[&]{return convert(bm);});
        run("StereoSGBM",[&]{return convert(sgbm);});

        // Ortak imzali fonksiyon pointer dizisi.
        const array<pair<string,Metric>,3> methods={{{"SAD",sad},
                                                     {"SSD",ssd},
                                                     {"ZNCC",zncc}}};
        Mat sadMap;
        for(auto method:methods) {
            Mat d=run(method.first,[&]{return blockMatch(L,B,method.second);});
            if(method.first=="SAD") sadMap=d;
        }
        Mat zero=run("SGM_0",[&]{return semiGlobal(L,B,0,0);});
        if(norm(zero,sadMap,NORM_INF)!=0)
            throw runtime_error("P1=P2=0 SAD ile uyusmadi.");
        run("SGM_orta",[&]{return semiGlobal(L,B,3,18);});
        run("SGM_yuksek",[&]{return semiGlobal(L,B,8,48);});
        cout<<"OpenCV "<<CV_VERSION<<"; "<<L.cols<<" x "<<L.rows
            <<"; 8 harita ve olcumler.csv kaydedildi.\n";
    } catch(const exception& e) {cerr<<e.what()<<'\n';return 1;}
    return 0;
}
