pathtracer

This is jsut a experement

Single-file CPU path tracer. BVH-accelerated, multithreaded, outputs a PPM to stdout.

Spheres only, three material types (diffuse, metal, dielectric), defocus blur camera.

build

g++ -O2 -std=c++17 -pthread pathtracer.cpp -o pathtracer
clang pathtracer.cpp -o pathtracer.exe
run

./pathtracer 1200 200 > out.ppm

args: image width, samples per pixel. Height is derived from a 16:9 aspect ratio.
Convert to png with imagemagick if you want: convert out.ppm out.png.

Progress prints to stderr, image data goes to stdout.