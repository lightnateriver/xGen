import os
from setuptools import find_packages, setup

with open(os.path.join(os.path.dirname(__file__), 'requirements.txt'), 'r') as f:
    install_requires = []
    for line in f.read().splitlines():
        if line.strip() and not line.startswith('#'):
            install_requires.append(line)

setup(
    name="x_base",
    version="3.0.6",
    description="x base.",
    packages=find_packages(),
    # Compiled fusion libraries belong to the separately installed xgen-ops wheel.
    package_data={"x_base": ["config/*.yaml"]},
    include_package_data=False,
    extras_require={"npu-fusion": ["xgen-ops==0.7.3"]},
    install_requires=install_requires,
    python_requires='>=3.11',
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
