make -C ./gen_results clean
make -C ../test_resnet clean

# Generate and compile BANG code from cuda kernels, get kernel.o in ./gen_results/obj
make -C ./gen_results
# Compile handwrite BANG kernel and host code, get kernel.o in ../test_resnet/obj_dev and hostcode.o in ../test_resnet/obj_host
make -C ../test_resnet


kernel_objs=()

for file in ./gen_results/obj_dev/*.o; do
    if [ -f "$file" ]; then
        kernel_objs+=("$file")
    fi
done

for file in ../test_resnet/obj_dev/*.o; do
    if [ -f "$file" ]; then
        base=$(basename "$file")
        if [ ! -f "./gen_results/obj_dev/$base" ]; then
            kernel_objs+=("$file")
        fi
    fi
done

if [ ${#kernel_objs[@]} -eq 0 ]; then
    echo "Error: No kernel *.o files found in either ./gen_results/obj or ../test_resnet/obj_dev"
    exit 1
fi

host_objs=()
for file in ../test_resnet/obj_host/*.o; do
    if [ -f "$file" ]; then
        host_objs+=("$file")
    fi
done

if [ ${#host_objs[@]} -eq 0 ]; then
    echo "Error: No host .o files found in ../test_resnet/obj_host"
    exit 1
fi


CXX="g++"
CXX_FLAGS="-std=c++17 -fPIC -pthread -Og"
LDFLAGS="-L${NEUWARE_HOME}/lib64 -lstdc++ -lpthread -lcnnl -lcnrt"

echo "Kernel object files:"
for obj in "${kernel_objs[@]}"; do
    echo "    $obj"
done

echo "Host object files:"
for obj in "${host_objs[@]}"; do
    echo "    $obj"
done

$CXX "${kernel_objs[@]}" "${host_objs[@]}" -o ../test_resnet/bin/test_resnet $CXX_FLAGS $LDFLAGS

if [ $? -eq 0 ]; then
    echo "Executable ../test_resnet/bin/test_resnet built successfully."
else
    echo "Build failed."
    exit 1
fi

../test_resnet/bin/test_resnet


