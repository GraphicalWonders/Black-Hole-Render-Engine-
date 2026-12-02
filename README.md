# Black-Hole-Render-Engine
Black Hole

A real-time render I wrote of a spinning (Kerr) black hole with an accretion disk, written in C++ with DirectX 12 and an HLSL compute shader. Light rays are traced backwards from the camera through the simulated Kerr spacetime, the disk is shaded with the relativistic redshift of the orbiting gas, and the turbulence in the disk comes from a 2D Navier-Stokes simulation that runs on the GPU for each frame. The image is finished with a bloom filter and ACES tonemapping.

The math, the approximations and how it was checked are explained in the writeup.

Feel free to download and use this code however you want, no credit needed! (Note that I'd be very happy if you came back and discussed the modifications you made if you made any!)

Requirements
Windows 10 or 11 with a GPU that supports DirectX 12 (feature level 12.0)
Visual Studio with the "Desktop development with C++" workload
vcpkg, integrated with Visual Studio
The libraries (SDL3, glm and DirectX-Headers) are listed in vcpkg.json and are installed automatically on the first build (unlike my previous projects which required you to download them and install them on your own)
(Note: I've only ran this on my own PC which has an AMD Radeon RX 7800 XT GPU and on Windows 11 on Visual Studio 2026, I doubt it'd work on Linux or any other IDE due to the nature of DirectX 12, but maybe I'll do a Vulkan version in the future for the Linux users.)

Building
Run vcpkg integrate install once if you have not already.
Open the solution in Visual Studio. In the project properties, under vcpkg, make sure "Use vcpkg Manifest" is set to Yes.
Build in Release x64 and run.

The shader is compiled when the program starts, so shaders/blackhole.hlsl has to be found. It is looked for in the working directory and in the folders next to and above the exe. If you move the exe somewhere else, copy the shaders folder along with it. SDL3.dll has to be next to the exe as well.

If something goes wrong on start-up, a message box shows the reason. Also if something comes up that you can't resolve, please do contact me and I'll help you!

The controls are fairly easy to understand and are displayed in a seperate window from the black hole render, have fun! 

in case the vcpkg.json file doesn't do its job I'll include links to the dependencies here: 

[glm](https://github.com/g-truc/glm),
[SDL3](https://github.com/libsdl-org/SDL/releases)

If you don't want to build this program on your own I've also included a build release that's just ready to run as soon as you download it. If it won't run however I highly recommend turning off Windows 11 smart app control.

Note: This program is fairly computationally demanding so I'm not sure it'll run on all systems, more testing needs to be done and please do report back with your performance if you want.

my contact information is neo05.lindquist@gmail.com if anyone wants to be sure to reach me. Normal pull requests also work just fine but I might be slower to respond.

https://github.com/user-attachments/assets/225896e0-ea92-4544-9294-0ff17e67f7e1
