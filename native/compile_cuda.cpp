// Build tool only. Use the same NVRTC frontend and exact floating point flags as the solver.
#include <nvrtc.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
#include <stdexcept>

static void check(nvrtcResult s) {
    if (s != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(s));
}
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    std::ifstream in(argv[1]);
    if (!in) return 3;
    std::string unit{std::istreambuf_iterator<char>(in), {}};
    nvrtcProgram prog;
    check(nvrtcCreateProgram(&prog,unit.c_str(),argv[1],0,nullptr,nullptr));
    std::vector<const char*> opts(argv+3,argv+argc);
    auto s=nvrtcCompileProgram(prog,opts.size(),opts.data());
    size_t n=0;
    check(nvrtcGetProgramLogSize(prog,&n));
    if (n>1) {
        std::vector<char> log(n);
        check(nvrtcGetProgramLog(prog,log.data()));
        std::cerr<<log.data();
    }
    check(s);
    check(nvrtcGetCUBINSize(prog,&n));
    if(!n) return 4;
    std::vector<char> cubin(n);
    check(nvrtcGetCUBIN(prog,cubin.data()));
    check(nvrtcDestroyProgram(&prog));
    std::ofstream out(argv[2],std::ios::binary);
    out.write(cubin.data(),n);
    return out.good()?0:5;
}
