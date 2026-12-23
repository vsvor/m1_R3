// Optional second check. Read X Y Z triples from stdin, one chamber.
// Scan every unordered pair without trees, float, or geometric pruning.
// build with g++ -O3 -std=c++17 -march=native -fopenmp audit.cpp -o audit
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
using I = std::int64_t;
constexpr I T = 500000000;
int main() {
    std::ios::sync_with_stdio(false);
    std::vector<I> x, y, z;
    I a,b,c;
    while (std::cin >> a >> b >> c) {
        if (a < 0 || a > 300000000 || b < -a || b > a || c < 0 || c > 300000000)
            return 2;
        x.push_back(a); y.push_back(b); z.push_back(c);
    }
    if (!std::cin.eof() || x.size() < 4) return 2;
    x.push_back(T/5); y.push_back(0); z.push_back(T/5);
    I best = 0;
    const I n = x.size();
    #pragma omp parallel for schedule(dynamic,64) reduction(max:best)
    for (I i=0; i<n; ++i) {
        I m = 0;
        const I xi=x[i], yi=y[i], zi=z[i];
        #pragma omp simd reduction(max:m)
        for (I j=0; j<=i; ++j) {
            const I u=xi+x[j], v=yi-y[j], w=zi+z[j];
            m = std::max(m, 3*u*u + v*v + 3*w*w);
        }
        best=std::max(best,m);
    }
    std::cout << n << " " << n*(n+1)/2 << " " << best << " " << 3*T*T << "\n";
    return best <= 3*T*T ? 0 : 1;
}
