# C++ Project Guidelines

## Build
- Use CMake to build.
- Prefer Ninja as the generator (`cmake -G Ninja`).
- Always enable compile commands export (`set(CMAKE_EXPORT_COMPILE_COMMANDS ON)`) in new CMakeLists.
- When the project already exists, still add it, but do not commit the change unless the user has granted permission.

## Docstrings
- Every function and class needs Doxygen-style docstrings at their declarations (usually in the header).
- Separate docstring blocks with at least one blank line (e.g. `@brief` then `@detail`).
- Document all parameters; specify `in` and/or `out` as well.

## Indentation
- Match a file's existing tabs/spaces when editing.
- Use 2-space indentation in new files.

## Code
- Apply `#pragma once` only to new files.
- Be const-correct on functions and variables.

## Tests
- When writing tests, the docstring must state what the test asserts.
- If possible, include an example.

## Comments
- Comment long code blocks so the flow is clear from comments alone.
