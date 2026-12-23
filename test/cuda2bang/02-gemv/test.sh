python3 gemv_gen.py
POLYGEIST_VECTORIZE_SIZE=256 POLYGEIST_GPU_KERNEL_BLOCK_SIZE=256 ../gen_bang_code.sh gemv.cu -o gemv.mlu
cncc --bang-arch=compute_60 -fPIC -std=c++17 -O3 -c gemv.mlu -o gemv.o
g++ -O3 -std=c++17 -I${NEUWARE_HOME}/include -L${NEUWARE_HOME}/lib64 gemv.cpp gemv.o -lcnrt -o gemv
./gemv
