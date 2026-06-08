cmake_minimum_required(VERSION 3.10)
project(argus_vio)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)
endif()

# ---- Dependencies ----
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(yaml-cpp REQUIRED)

# ---- Library ----
add_library(${PROJECT_NAME}_core
  src/math_utils.cpp
  src/imu_processor.cpp
  src/feature_tracker.cpp
  src/msckf.cpp
)

target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}_core
  ${OpenCV_LIBS}
  yaml-cpp
)

ament_target_dependencies(${PROJECT_NAME}_core
  rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs
  cv_bridge image_transport
)

# ---- Node Executable ----
add_executable(argus_vio_node src/argus_vio_node.cpp)
target_link_libraries(argus_vio_node ${PROJECT_NAME}_core)
ament_target_dependencies(argus_vio_node
  rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs
  cv_bridge image_transport
)

# ---- Install ----
install(TARGETS ${PROJECT_NAME}_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS argus_vio_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
  OPTIONAL
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME}_core)
ament_export_dependencies(rclcpp sensor_msgs nav_msgs geometry_msgs Eigen3 OpenCV)

ament_package()
