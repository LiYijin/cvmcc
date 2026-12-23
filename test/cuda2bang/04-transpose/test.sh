python3 trans_gen.py
POLYGEIST_VECTORIZE_SIZE=1 POLYGEIST_GPU_KERNEL_BLOCK_SIZE=128 ../gen_bang_code.sh transpose.cu -o transpose.mlu
cncc --bang-arch=compute_60 -fPIC -std=c++17 -O3 -c transpose.mlu -o transpose.o
g++ -O3 -std=c++17 -I${NEUWARE_HOME}/include -L${NEUWARE_HOME}/lib64 transpose.cpp transpose.o -lcnrt -o transpose
./transpose
