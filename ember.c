// EmberC: a byte-level causal attention language model.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>

enum { D = 24, T = 16, V = 256, LIMIT = 1<<22 };
typedef struct {
    float token[V][D], pos[T][D];
    float q[D][D], k[D][D], v[D][D], out[V][D], bias[V];
} Model;
static Model m, g;
static unsigned char corpus[LIMIT], alphabet[V];
static int count;
static uint32_t rng = 42;

static void fail(const char *s) { fprintf(stderr,"%s\n",s); exit(1); }
static double uniform(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng / 4294967296.0;
}
static float weight(void) { return (float)(0.4 * uniform() - 0.2); }
static void init(void) {
    for(int j=0;j<D;j++) {
        for(int i=0;i<V;i++) {
            m.token[i][j]=weight();
            m.out[i][j]=weight();
        }
        for(int i=0;i<T;i++) m.pos[i][j]=weight();
        for(int i=0;i<D;i++) {
            m.q[i][j]=weight();
            m.k[i][j]=weight();
            m.v[i][j]=weight();
        }
    }
}
static void softmax(float *a,int n) {
    float peak=a[0], sum=0;
    for(int i=1;i<n;i++) peak=fmaxf(peak,a[i]);
    for(int i=0;i<n;i++) sum+=(a[i]=expf(a[i]-peak));
    for(int i=0;i<n;i++) a[i]/=sum;
}

// Only the last query is needed to predict the byte after this window.
// With target < 0, sample instead of computing gradients.
static double step(const unsigned char *s,int target,float temperature) {
    float x[T][D], q[D]={0}, k[T][D]={{0}}, v[T][D]={{0}};
    float a[T]={0}, h[D]={0}, p[V], scale=1/sqrtf(D);
    for(int t=0;t<T;t++) for(int j=0;j<D;j++)
        x[t][j]=m.token[s[t]][j]+m.pos[t][j];
    for(int i=0;i<D;i++) for(int j=0;j<D;j++) {
        q[i]+=m.q[i][j]*x[T-1][j];
        for(int t=0;t<T;t++) {
            k[t][i]+=m.k[i][j]*x[t][j];
            v[t][i]+=m.v[i][j]*x[t][j];
        }
    }
    for(int t=0;t<T;t++) for(int i=0;i<D;i++)
        a[t]+=q[i]*k[t][i]*scale;
    softmax(a,T);
    for(int i=0;i<D;i++) {
        h[i]=x[T-1][i];
        for(int t=0;t<T;t++) h[i]+=a[t]*v[t][i];
        h[i]=tanhf(h[i]);
    }
    for(int b=0;b<count;b++) {
        int c=alphabet[b];
        p[b]=m.bias[c];
        for(int i=0;i<D;i++) p[b]+=m.out[c][i]*h[i];
        p[b]/=temperature;
    }
    softmax(p,count);
    if(target<0) {
        double r=uniform();
        for(int b=0;b<count;b++) if((r-=p[b])<=0) return alphabet[b];
        return alphabet[count-1];
    }

    // Backpropagate cross-entropy through the output and residual path.
    memset(&g,0,sizeof g);
    double loss=0;
    float dh[D]={0}, dx[T][D]={{0}}, da[T]={0}, mean=0;
    for(int b=0;b<count;b++) {
        int c=alphabet[b];
        if(c==target) loss=-log(fmax(p[b],1e-30));
        float d=(p[b]-(c==target))/temperature;
        g.bias[c]=d;
        for(int i=0;i<D;i++) {
            g.out[c][i]=d*h[i];
            dh[i]+=d*m.out[c][i];
        }
    }
    for(int i=0;i<D;i++) {
        dh[i]*=1-h[i]*h[i];
        dx[T-1][i]=dh[i];
        for(int t=0;t<T;t++) da[t]+=dh[i]*v[t][i];
    }
    // Softmax couples every attention score to the weighted mean.
    for(int t=0;t<T;t++) mean+=a[t]*da[t];
    for(int t=0;t<T;t++) {
        float ds=a[t]*(da[t]-mean)*scale;
        for(int i=0;i<D;i++) {
            float dq=ds*k[t][i], dk=ds*q[i], dv=a[t]*dh[i];
            for(int j=0;j<D;j++) {
                g.q[i][j]+=dq*x[T-1][j];
                g.k[i][j]+=dk*x[t][j];
                g.v[i][j]+=dv*x[t][j];
                dx[T-1][j]+=dq*m.q[i][j];
                dx[t][j]+=dk*m.k[i][j]+dv*m.v[i][j];
            }
        }
    }
    for(int t=0;t<T;t++) for(int j=0;j<D;j++) {
        g.token[s[t]][j]+=dx[t][j];
        g.pos[t][j]=dx[t][j];
    }
    return loss;
}

static void update(float rate) {
#define SGD(field) m.field -= rate*g.field
    for(int b=0;b<count;b++) {
        int c=alphabet[b];
        SGD(bias[c]);
        for(int j=0;j<D;j++) { SGD(token[c][j]); SGD(out[c][j]); }
    }
    for(int i=0;i<T;i++) for(int j=0;j<D;j++) SGD(pos[i][j]);
    for(int i=0;i<D;i++) for(int j=0;j<D;j++) {
        SGD(q[i][j]); SGD(k[i][j]); SGD(v[i][j]);
    }
#undef SGD
}

static int number(char *arg) {
    char *end;
    errno=0;
    long n=strtol(arg,&end,10);
    if(errno || *end || n<1 || n>10000000) fail("Expected 1 to 10000000");
    return (int)n;
}
static void train(const char *path,int steps) {
    FILE *f=fopen(path,"rb");
    if(!f) fail("Cannot open corpus");
    size_t n=fread(corpus,1,LIMIT,f);
    if(n<=T || fgetc(f)!=EOF || ferror(f)) fail("Use 17 bytes to 4 MiB");
    fclose(f);
    int seen[V]={0};
    for(size_t i=0;i<n;i++) seen[corpus[i]]=1;
    for(int i=0;i<V;i++) if(seen[i]) alphabet[count++]=i;
    init();
    printf("%zu bytes | %d symbols | %zu parameters\n",n,count,sizeof m/sizeof(float));
    double loss=0;
    for(int i=1;i<=steps;i++) {
        size_t start=(size_t)(uniform()*(n-T));
        loss+=step(corpus+start,corpus[start+T],1);
        update(0.07f*(1-0.8f*i/steps));
        if(i%1000==0 || i==steps) {
            printf("%7d  train loss %.4f nats/byte\n",i,loss/((i-1)%1000+1));
            loss=0;
        }
    }
    f=fopen("ember.bin","wb");
    if(!f || fwrite("EMB1",1,4,f)!=4 || !fwrite(&count,sizeof count,1,f)
       || !fwrite(alphabet,V,1,f) || !fwrite(&m,sizeof m,1,f) || fclose(f))
        fail("Cannot save ember.bin");
}
static void generate(const char *prompt,int length,float temp) {
    FILE *f=fopen("ember.bin","rb");
    char magic[4];
    if(!f || fread(magic,1,4,f)!=4 || memcmp(magic,"EMB1",4)
       || !fread(&count,sizeof count,1,f) || count<1 || count>V
       || !fread(alphabet,V,1,f) || !fread(&m,sizeof m,1,f))
        fail("Missing or invalid ember.bin. Train first.");
    fclose(f);
    unsigned char window[T];
    size_t n=strlen(prompt), used=n<T?n:T;
    memset(window,' ',T);
    memcpy(window+T-used,prompt+n-used,used);
    fputs(prompt,stdout);
    for(int i=0;i<length;i++) {
        int c=(int)step(window,-1,temp);
        putchar(c);
        memmove(window,window+1,T-1);
        window[T-1]=(unsigned char)c;
    }
    putchar('\n');
}
int main(int argc,char **argv) {
    if(argc==4 && !strcmp(argv[1],"train")) train(argv[2],number(argv[3]));
    else if(argc==5 && !strcmp(argv[1],"sample")) {
        char *end;
        float temp=strtof(argv[4],&end);
        if(*end || !(temp>=0.05f && temp<=5)) fail("Temperature range 0.05 to 5");
        generate(argv[2],number(argv[3]),temp);
    } else fail("Usage: ember train FILE STEPS | ember sample PROMPT BYTES TEMPERATURE");
    return 0;
}
