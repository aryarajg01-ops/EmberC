// Compare analytic derivatives against central finite differences.
#define main ember_cli
#include "ember.c"
#undef main
#include <assert.h>

int main(void) {
    const unsigned char s[]="abcabcabcabcabca";
    count=3;
    memcpy(alphabet,"abc",3);
    init();
    double before=step(s,'b',1);
    Model analytic=g;
#define CHECK(field) do { \
    float old=m.field; \
    m.field=old+0.02f; double hi=step(s,'b',1); \
    m.field=old-0.02f; double lo=step(s,'b',1); \
    m.field=old; \
    assert(fabs((hi-lo)/0.04-analytic.field)<0.00005); \
} while(0)
    CHECK(bias['a']);
    CHECK(out['b'][3]);
    CHECK(token['a'][5]);
    CHECK(pos[15][7]);
    CHECK(q[2][5]);
    CHECK(k[3][4]);
    CHECK(v[1][2]);
    step(s,'b',1);
    update(0.01f);
    assert(step(s,'b',1)<before);
    puts("Gradient and loss checks passed");
}
