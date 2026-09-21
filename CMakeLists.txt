cmake_minimum_required(VERSION 3.20.6...3.22.6 FATAL_ERROR)

project(CT_Ultrasound_Registration)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://www.slicer.org/wiki/Documentation/Nightly/Extensions/CT_Ultrasound_Registration")
set(EXTENSION_CONTRIBUTORS "Liam O'Connor (Applied Perception Lab), Mina Masoumi (Applied Perception Lab)")
set(EXTENSION_DESCRIPTION "This project is designed as a module for 3D Slicer. The module will be able to use landmarks registered by the user from the ultrasound to register an ultra sound slice to a paired CT scan.")
set(EXTENSION_ICONURL "https://www.example.com/Slicer/Extensions/CT_Ultrasound_Registration.png")
set(EXTENSION_SCREENSHOTURLS "https://www.example.com/Slicer/Extensions/CT_Ultrasound_Registration/Screenshots/1.png")
set(EXTENSION_DEPENDS "NA") # Specified as a list or "NA" if no dependencies

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(Registration)
## NEXT_MODULE

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
