import glob
from setuptools import setup
from torch_mlu.utils.cpp_extension import MLUExtension, BuildExtension

sources = glob.glob("mlu_custom_ext/src/*.cpp") + glob.glob("mlu_custom_ext/src/mlu/*.mlu")
setup(
    ext_modules=[
        MLUExtension(
            name="mlu_custom_ext._C",
            sources=sources,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "cncc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
)
