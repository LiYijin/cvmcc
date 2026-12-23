POLYGEIST_VECTORIZE_SIZE=512 POLYGEIST_GPU_KERNEL_BLOCK_SIZE=512 ../gen_bang_code.sh vecmul.cu -o vecmul.mlu
cncc --bang-arch=compute_60 -fPIC -std=c++17 -O3 -c vecmul.mlu -o vecmul.o
g++ -O3 -std=c++17 -I${NEUWARE_HOME}/include -L${NEUWARE_HOME}/lib64 vecmul.cpp vecmul.o -lcnrt -o vecmul
./vecmul
