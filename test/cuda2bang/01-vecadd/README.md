# cce-experiment/01-vecadd

Execute `bash gen_cce_code.sh` to generate BANG code from CUDA code. .cce file can be assigned by `-bang-dump-file=vecadd.mlu`.

The `vecadd.mlu.ok` is the hand-writted correct BANG code, is used for comparison and check during debugging.

The `vecadd.mlu` is generated BANG codes.

You can compile the generated vecadd.mlu on experiments/
```
source env.sh
./build_bang.sh --mlu370
```