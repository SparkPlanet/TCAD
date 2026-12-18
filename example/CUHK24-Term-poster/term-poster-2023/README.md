# Term Poster Templates
![Tex](https://img.shields.io/badge/engine-xelatex-orange.svg?style=flat)

This is a simple customized latex template for personal term posters. It is very clean and light-weighted. Thanks [Leon](https://github.com/zleonhe) for his contribution.

# Build

Clone this repository and use `lualatex` to compile the source file `poster.tex`.
```shell
lualatex poster.tex
```

A `Makefile` is provided to simplify the building process.

- Simple run `make fast`, you can build the project once, which is exactly equivalent to a single `lualatex example.tex` step.
- To build with references, please specify target `make all` or `make`.
- You may want to change the name of the main source file `poster.tex`. You can either change the default name in `Makefile` directly, or explicitly specify `make PROJECT=name`.

