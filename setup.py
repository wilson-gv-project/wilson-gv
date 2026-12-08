from setuptools import find_packages, setup

setup(
    name="wilson_suite",
    version="0.1.0",
    description="Simulation of vibrational wave-mixing spectroscopy under detuning from electronic resonance",
    author="Vanda Le, Magnus Ringholm",
    url="https://github.com/wilson-gv-project/wilson-gv",
    license_expression="LGPL-3.0-or-later",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"wilson_suite": ["data_for_tests/**/*"]},
    include_package_data=True,
    install_requires=[
        "numpy",
        "scipy",
        "matplotlib",
        "CQCParse @ git+https://github.com/wilson-gv-project/CQCParse.git@v0.1.0",
    ],
    extras_require={"dev": ["pytest", "pytest-cov"]},
    python_requires=">=3.12",
)
