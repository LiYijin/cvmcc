python3 solve_gen.py
POLYGEIST_VECTORIZE_SIZE=256 POLYGEIST_GPU_KERNEL_BLOCK_SIZE=256 ../gen_bang_code.sh solve.cu -o solve.mlu
cncc --bang-arch=compute_60 -fPIC -std=c++17 -O3 -c solve.mlu -o solve.o
g++ -O3 -std=c++17 -I${NEUWARE_HOME}/include -L${NEUWARE_HOME}/lib64 solve.cpp solve.o -lcnrt -o solve
./solve
