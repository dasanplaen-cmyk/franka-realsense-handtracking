cmake_minimum_required(VERSION 3.8)
project(cartesian_impedance_twist_controller)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  # The control loop runs at 1 kHz: never build it without optimisation by accident.
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# The control law (reference generator, impedance law, robot model) does not
# depend on ros2_control. Turning this option OFF builds and tests only that
# core, e.g. on a machine without ros2_control.
option(BUILD_CONTROLLER_PLUGIN "Build the ros2_control controller plugin" ON)

find_package(ament_cmake REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(orocos_kdl_vendor REQUIRED)
find_package(urdf REQUIRED)

###############################################################################
# Core library: robot model (KDL) + header-only control laws
###############################################################################
add_library(${PROJECT_NAME}_core SHARED
  src/kdl_robot_model.cpp
)
target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(${PROJECT_NAME}_core PUBLIC Eigen3::Eigen)
ament_target_dependencies(${PROJECT_NAME}_core PUBLIC
  kdl_parser
  orocos_kdl_vendor
  urdf
)

set(PROJECT_LIBRARIES ${PROJECT_NAME}_core)

###############################################################################
# ros2_control plugin
###############################################################################
if(BUILD_CONTROLLER_PLUGIN)
  set(PLUGIN_DEPENDENCIES
    controller_interface
    geometry_msgs
    hardware_interface
    pluginlib
    rcl_interfaces
    rclcpp
    rclcpp_lifecycle
    realtime_tools
  )
  foreach(dependency IN LISTS PLUGIN_DEPENDENCIES)
    find_package(${dependency} REQUIRED)
  endforeach()

  add_library(${PROJECT_NAME} SHARED
    src/cartesian_impedance_twist_controller.cpp
  )
  target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  )
  target_link_libraries(${PROJECT_NAME} PUBLIC ${PROJECT_NAME}_core)
  ament_target_dependencies(${PROJECT_NAME} PUBLIC ${PLUGIN_DEPENDENCIES})
  target_compile_definitions(${PROJECT_NAME} PRIVATE
    "CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_BUILDING_DLL")

  pluginlib_export_plugin_description_file(
    controller_interface cartesian_impedance_twist_controller.xml)

  list(APPEND PROJECT_LIBRARIES ${PROJECT_NAME})
  ament_export_dependencies(${PLUGIN_DEPENDENCIES})
else()
  message(WARNING
    "BUILD_CONTROLLER_PLUGIN is OFF: the ros2_control plugin is NOT built, "
    "only the core library and its tests.")
endif()

###############################################################################
# Install
###############################################################################
install(
  DIRECTORY include/
  DESTINATION include/${PROJECT_NAME}
)
install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)
install(
  TARGETS ${PROJECT_LIBRARIES}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

###############################################################################
# Tests
###############################################################################
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_twist_reference_generator test/test_twist_reference_generator.cpp)
  target_link_libraries(test_twist_reference_generator ${PROJECT_NAME}_core)

  ament_add_gtest(test_closed_loop test/test_closed_loop.cpp)
  target_link_libraries(test_closed_loop ${PROJECT_NAME}_core)
  target_compile_definitions(test_closed_loop PRIVATE
    TEST_URDF_PATH="${CMAKE_CURRENT_SOURCE_DIR}/test/urdf/fr3_test.urdf")

  # Loads the plugin in a real controller manager with mock hardware.
  find_package(launch_testing_ament_cmake QUIET)
  if(BUILD_CONTROLLER_PLUGIN AND launch_testing_ament_cmake_FOUND)
    add_launch_test(test/test_controller_mock_hardware.py TIMEOUT 180)
  endif()
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 kdl_parser orocos_kdl_vendor urdf)
ament_package()
