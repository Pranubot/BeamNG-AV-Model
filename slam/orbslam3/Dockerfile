# ORB-SLAM3 v1.0 (headless) for offline runs on exported sessions (tools/export_slam).
#
#   docker build -t avmap/orbslam3 slam/orbslam3
#   python -m tools.run_orbslam --mode stereo        # wraps docker run
#
# Ubuntu 20.04 + apt OpenCV 4.2 + Pangolin v0.6 is the widely used working combo.
# Patches applied to upstream:
#   * CMake asks for OpenCV 4.4; 4.2 works -> relax the version check
#   * -std=c++11 -> c++14 (Sophus / Pangolin headers need it with gcc 9)
#   * stereo_kitti / rgbd_tum: viewer off (no display in the container)
#   * stereo_kitti: save the trajectory in TUM format (timestamps) instead of KITTI
#   * Settings: a "Rectified" stereo pair has no camera 2, but v1.0 leaves the
#     camera pointers uninitialized (Settings.h) and operator<< dereferences
#     originalCalib2_ unconditionally -> segfault right after loading settings
#     (also hits upstream's own KITTI stereo example). Initialize the pointers to
#     nullptr and skip the camera 2 print when it is null (first of the two
#     identical stereo checks in Settings.cc).
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates pkg-config \
        libeigen3-dev libopencv-dev libglew-dev libgl1-mesa-dev libegl1-mesa-dev \
        libboost-dev libboost-serialization-dev libssl-dev libpython3-dev python3 \
    && rm -rf /var/lib/apt/lists/*

ARG PANGOLIN_REF=v0.6
RUN git clone --depth 1 --branch ${PANGOLIN_REF} https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin \
    && cmake -S /opt/Pangolin -B /opt/Pangolin/build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF \
        -DBUILD_TESTS=OFF -DCMAKE_CXX_FLAGS="-Wno-error" \
    && cmake --build /opt/Pangolin/build -j"$(nproc)" \
    && cmake --install /opt/Pangolin/build \
    && rm -rf /opt/Pangolin

ARG ORBSLAM3_REF=v1.0-release
RUN git clone --depth 1 --branch ${ORBSLAM3_REF} https://github.com/UZ-SLAMLab/ORB_SLAM3.git /opt/ORB_SLAM3
WORKDIR /opt/ORB_SLAM3
RUN sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4.2)/' CMakeLists.txt \
    && sed -i 's/++11/++14/g' CMakeLists.txt Thirdparty/*/CMakeLists.txt \
    && sed -i 's/System::STEREO,true)/System::STEREO,false)/' Examples/Stereo/stereo_kitti.cc \
    && sed -i 's/System::RGBD,true)/System::RGBD,false)/' Examples/RGB-D/rgbd_tum.cc \
    && sed -i 's/SaveTrajectoryKITTI("CameraTrajectory.txt")/SaveTrajectoryTUM("CameraTrajectory.txt")/' \
        Examples/Stereo/stereo_kitti.cc \
    && sed -i '0,/if(settings.sensor_ == System::STEREO || settings.sensor_ == System::IMU_STEREO){/s//if((settings.sensor_ == System::STEREO || settings.sensor_ == System::IMU_STEREO) \&\& settings.originalCalib2_){/' \
        src/Settings.cc \
    && test "$(grep -c 'IMU_STEREO) && settings.originalCalib2_){' src/Settings.cc)" = 1 \
    && sed -i -e 's/GeometricCamera\* calibration1_, \*calibration2_;/GeometricCamera* calibration1_ = nullptr, *calibration2_ = nullptr;/' \
              -e 's/GeometricCamera\* originalCalib1_, \*originalCalib2_;/GeometricCamera* originalCalib1_ = nullptr, *originalCalib2_ = nullptr;/' \
        include/Settings.h \
    && test "$(grep -c 'Calib.*= nullptr\|calibration.*= nullptr' include/Settings.h)" = 2 \
    && grep -q 'STEREO,false' Examples/Stereo/stereo_kitti.cc \
    && grep -q 'RGBD,false' Examples/RGB-D/rgbd_tum.cc \
    && grep -q 'SaveTrajectoryTUM("CameraTrajectory.txt")' Examples/Stereo/stereo_kitti.cc

# build.sh builds the third-party libs, unpacks the vocabulary, then everything.
# MAKEFLAGS caps parallelism; ORB-SLAM3 needs ~2 GB RAM per compile job.
ARG JOBS=4
RUN sed -i "s/make -j[0-9]*/make -j${JOBS}/" build.sh && chmod +x build.sh && ./build.sh \
    && test -x Examples/Stereo/stereo_kitti && test -x Examples/RGB-D/rgbd_tum \
    && test -f Vocabulary/ORBvoc.txt

ENV LD_LIBRARY_PATH=/usr/local/lib:/opt/ORB_SLAM3/lib:/opt/ORB_SLAM3/Thirdparty/DBoW2/lib:/opt/ORB_SLAM3/Thirdparty/g2o/lib
WORKDIR /data
