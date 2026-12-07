# Mojolt 1.2.0

Mojolt is an MIT-licensed WebSocket client and server library for Mojo 1.2.0,
based on [mojo-websockets](https://github.com/msaelices/mojo-websockets).
This recipe supports Linux x86-64 only. It pins the source to commit
`ce5edcf7b4cfcd4145f80042faac208b0f09fec5` and the compiler to exactly 1.2.0.
The revision is a Git commit SHA, not an archive SHA256 checksum.
The recipe and its local tests are distributed under the
[MIT license](https://github.com/ersh04/mojolt/blob/ce5edcf7b4cfcd4145f80042faac208b0f09fec5/LICENSE).
The package metadata uses `LICENSE` from that pinned source checkout. Do not add
a second `LICENSE` beside this recipe: rattler-build 0.30 tries to copy both files
to `info/licenses/LICENSE` and fails because the destination already exists.

The build invokes the upstream native and package targets. It installs
`lib/mojo/mojolt.mojoc`, `lib/mojolt/transport.o`, `lib/libmojolt_native.a`,
native headers, example sources, the MIT license, and upstream documentation.
It does not compile example applications for distribution.

## Build and test

From the modular-community checkout, using Pixi 0.84.2:

```sh
pixi install --locked
pixi run rattler-build build --recipe recipes/mojolt/recipe.yaml \
  -c https://conda.modular.com/max -c conda-forge \
  --output-dir output/mojolt
```

The test environment copies the upstream test consumers, native test inputs,
and two test scripts; it does not copy `src` or a locally precompiled package.
Both the native object and static archive are linked into a smoke application.
The existing test fixtures are compiled against the installed package without
`-I`, and the complete upstream unit and WebSocket integration suite runs.
The Linux test runner needs an x86-64-v3 CPU, glibc 2.34 or newer, and a system
C compiler available as `cc`, as required by the Mojo SDK and native tests.
Python is a build/test dependency, not a runtime dependency of Mojolt.

## Use the installed package

After the recipe is accepted and its package is published, add
`https://repo.prefix.dev/modular-community`, `https://conda.modular.com/max`,
and `conda-forge` to the consumer workspace channels, then run:

```sh
pixi add mojolt==1.2.0
```

Compile applications inside the active environment, explicitly linking one
installed native input:

```sh
mojo build app.mojo -Xlinker "$CONDA_PREFIX/lib/mojolt/transport.o" -o app
```

`$CONDA_PREFIX/lib/libmojolt_native.a` is the equivalent static alternative.
Imports such as `from mojolt.websockets.sync.server import Server` use the
installed package automatically.

For another release, update the source revision and package version together.
Increment `build.number` when changing an already published version's recipe.
