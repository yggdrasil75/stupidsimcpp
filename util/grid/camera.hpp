#ifndef camera_hpp
#define camera_hpp

#include "../../eigen/Eigen/Dense"
#include <cmath>
#include "../basicdefines.hpp"

using Eigen::Vector3f;
using Eigen::Matrix3f;

///@brief A position to use like any other, which also remembers what floats round away far from the world's center
class ExactPosition : public Vector3f {
    Vector3f rest = Vector3f::Zero();

    ExactPosition(double px, double py, double pz) : Vector3f(float(px), float(py), float(pz)), rest(float(px - double(x())), float(py - double(y())), float(pz - double(z()))) {}

public:
    ExactPosition() : Vector3f(Vector3f::Zero()) {}
    ExactPosition(const Vector3f& p) : Vector3f(p) {}
    ExactPosition(const Eigen::Vector3d& p) : ExactPosition(p.x(), p.y(), p.z()) {}
    template<typename D> ExactPosition(const Eigen::MatrixBase<D>& p) : ExactPosition(typename D::PlainObject(p)) {}
    template<typename D> ExactPosition& operator=(const Eigen::MatrixBase<D>& p) { return *this = ExactPosition(p); }
    template<typename D> ExactPosition& operator+=(const Eigen::MatrixBase<D>& by) { return *this = *this + by; }
    template<typename D> ExactPosition& operator-=(const Eigen::MatrixBase<D>& by) { return *this = *this - by; }
    template<typename D> ExactPosition operator+(const Eigen::MatrixBase<D>& other) const {
        const typename D::PlainObject by(other);
        return ExactPosition(at(0) + double(by[0]), at(1) + double(by[1]), at(2) + double(by[2]));
    }
    template<typename D> ExactPosition operator-(const Eigen::MatrixBase<D>& other) const {
        const typename D::PlainObject by(other);
        return ExactPosition(at(0) - double(by[0]), at(1) - double(by[1]), at(2) - double(by[2]));
    }
    Vector3f operator-(const ExactPosition& from) const { return Vector3f(float(at(0) - from.at(0)), float(at(1) - from.at(1)), float(at(2) - from.at(2))); }

    double at(int axis) const { return double((*this)[axis]) + double(rest[axis]); }
    Eigen::Vector3d exact() const { return Eigen::Vector3d(at(0), at(1), at(2)); }
};

struct Camera {
    ExactPosition origin;
    Vector3f direction;
    Vector3f up;
    float fov;
    float movementSpeed;
    float rotationSpeed;

    Camera() : origin(Vector3f(0,0,0)), direction(Vector3f(0,0,0)), up(Vector3f(0,0,0)), fov(80), movementSpeed(10), rotationSpeed(10) {}
    
    Camera(const ExactPosition& pos, const Vector3f& viewdir, const Vector3f& up, float fov = 80,
           float moveSpeed = 1.0f, float rotSpeed = 0.5f) 
        : origin(pos), direction(viewdir.normalized()), up(up.normalized()), fov(fov), movementSpeed(moveSpeed), rotationSpeed(rotSpeed) {}
    
    void rotateYaw(float angle) {
        angle *= rotationSpeed;
        Matrix3f rotation;
        rotation = Eigen::AngleAxisf(angle, up);
        direction = rotation * direction;
        direction.normalize();
    }
    
    void rotatePitch(float angle) {
        angle *= rotationSpeed;
        Vector3f right = direction.cross(up).normalized();
        
        // Rotate around right vector (pitch)
        Matrix3f rotation;
        rotation = Eigen::AngleAxisf(angle, right);
        direction = rotation * direction;
        direction.normalize();
        
        // Recalculate up vector to maintain orthogonality
        up = right.cross(direction).normalized();
    }

    void moveForward(float distance) {
        origin += forward() * distance * movementSpeed;
    }
    
    void moveBackward(float distance) {
        origin -= forward() * distance * movementSpeed;
    }
    
    void moveRight(float distance) {
        origin += right() * distance * movementSpeed;
    }
    
    void moveLeft(float distance) {
        origin -= right() * distance * movementSpeed;
    }
    
    void moveUp(float distance) {
        origin += up * distance * movementSpeed;
    }
    
    void moveDown(float distance) {
        origin -= up * distance * movementSpeed;
    }

    Vector3f forward() const {
        return direction.normalized();
    }

    Vector3f right() const {
        return basisRight();
    }

    void orthonormalBasis(Vector3f& outRight, Vector3f& outUp, Vector3f& outForward) const {
        outForward = direction.normalized();

        Vector3f desiredUp = up;
        if (!desiredUp.allFinite() || desiredUp.squaredNorm() < 1e-12f) {
            desiredUp = Vector3f(0, 1, 0);
        }

        Vector3f u = desiredUp - outForward * outForward.dot(desiredUp);
        if (u.squaredNorm() < 1e-8f) {
            Vector3f fallback = (std::fabs(outForward.y()) < 0.999f)
                                    ? Vector3f(0, 1, 0)
                                    : Vector3f(0, 0, 1);
            u = fallback - outForward * outForward.dot(fallback);
        }
        outUp = u.normalized();
        outRight = outForward.cross(outUp).normalized();
    }

    Vector3f basisRight() const {
        Vector3f r, u, f;
        orthonormalBasis(r, u, f);
        return r;
    }

    Vector3f basisUp() const {
        Vector3f r, u, f;
        orthonormalBasis(r, u, f);
        return u;
    }

    float fovRad() const {
        return fov * (M_PI / 180.0f);
    }
    
    void lookAt(const ExactPosition& target) {
        direction = (target - origin).normalized();
        
        Vector3f worldUp(0, 1, 0);
        if (direction.cross(worldUp).norm() < 0.001f) {
            worldUp = Vector3f(0, 0, 1);
        }
        
        Vector3f right = direction.cross(worldUp).normalized();
        up = right.cross(direction).normalized();
    }
    
    void setPosition(const ExactPosition& pos) {
        origin = pos;
    }
    
    // Set view direction directly
    void setDirection(const Vector3f& dir) {
        direction = dir.normalized();
        // Recalculate up
        Vector3f worldUp(0, 1, 0);
        Vector3f right = direction.cross(worldUp).normalized();
        up = right.cross(direction).normalized();
    }
    
    // Get view matrix (lookAt matrix)
    Eigen::Matrix4f getViewMatrix() const {
        Vector3f f = forward();
        Vector3f r = right();
        Vector3f u = up;
        
        Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
        
        view(0, 0) = r.x();
        view(0, 1) = r.y();
        view(0, 2) = r.z();
        view(1, 0) = u.x();
        view(1, 1) = u.y();
        view(1, 2) = u.z();
        view(2, 0) = -f.x();
        view(2, 1) = -f.y();
        view(2, 2) = -f.z();
        
        view(0, 3) = -r.dot(origin);
        view(1, 3) = -u.dot(origin);
        view(2, 3) = f.dot(origin);
        
        return view;
    }
    
    // Get projection matrix (perspective)
    Eigen::Matrix4f getProjectionMatrix(float aspectRatio, float nearPlane = 0.1f, float farPlane = 1000.0f) const {
        float fovrad = fovRad();
        float tanHalfFov = tan(fovrad / 2.0f);
        
        Eigen::Matrix4f projection = Eigen::Matrix4f::Zero();
        
        projection(0, 0) = 1.0f / (aspectRatio * tanHalfFov);
        projection(1, 1) = 1.0f / tanHalfFov;
        projection(2, 2) = -(farPlane + nearPlane) / (farPlane - nearPlane);
        projection(3, 2) = -1.0f;
        projection(2, 3) = -(2.0f * farPlane * nearPlane) / (farPlane - nearPlane);
        
        return projection;
    }
    
    void mouseLook(float deltaX, float deltaY) {
        float yaw = -deltaX * 0.001f;
        float pitch = -deltaY * 0.001f;
        
        rotateYaw(yaw);
        rotatePitch(pitch);
    }
};

struct Camera2D {
    Eigen::Vector2f origin;
    float rotation;
    float viewWidth;
    float movementSpeed;
    float rotationSpeed;

    Camera2D() : origin(Eigen::Vector2f(0,0)), rotation(0.0f), viewWidth(10.0f), movementSpeed(10.0f), rotationSpeed(10.0f) {}
    
    Camera2D(const Eigen::Vector2f& pos, float rot = 0.0f, float vw = 10.0f, float moveSpeed = 1.0f, float rotSpeed = 0.5f) 
        : origin(pos), rotation(rot), viewWidth(vw), movementSpeed(moveSpeed), rotationSpeed(rotSpeed) {}
    
    void rotate(float angle) {
        rotation += angle * rotationSpeed;
    }

    void moveForward(float distance) {
        origin += forward() * distance * movementSpeed;
    }
    
    void moveBackward(float distance) {
        origin -= forward() * distance * movementSpeed;
    }
    
    void moveRight(float distance) {
        origin += right() * distance * movementSpeed;
    }
    
    void moveLeft(float distance) {
        origin -= right() * distance * movementSpeed;
    }
    
    void moveUp(float distance) {
        origin.y() += distance * movementSpeed;
    }
    
    void moveDown(float distance) {
        origin.y() -= distance * movementSpeed;
    }

    Eigen::Vector2f forward() const {
        return Eigen::Vector2f(cos(rotation), sin(rotation));
    }

    Eigen::Vector2f right() const {
        return Eigen::Vector2f(cos(rotation - M_PI / 2.0f), sin(rotation - M_PI / 2.0f));
    }
    
    void lookAt(const Eigen::Vector2f& target) {
        Eigen::Vector2f dir = target - origin;
        rotation = atan2(dir.y(), dir.x());
    }
    
    void setPosition(const Eigen::Vector2f& pos) {
        origin = pos;
    }
    
    void setDirection(const Eigen::Vector2f& dir) {
        rotation = atan2(dir.y(), dir.x());
    }
    
    Eigen::Matrix3f getViewMatrix() const {
        Eigen::Vector2f f = forward();
        Eigen::Vector2f r = right();
        
        Eigen::Matrix3f view = Eigen::Matrix3f::Identity();
        
        view(0, 0) = r.x();
        view(0, 1) = r.y();
        view(1, 0) = -f.x();
        view(1, 1) = -f.y();
        
        view(0, 2) = -r.dot(origin);
        view(1, 2) = f.dot(origin);
        
        return view;
    }
    
    Eigen::Matrix3f getProjectionMatrix(float aspectRatio) const {
        float height = viewWidth / aspectRatio;
        
        Eigen::Matrix3f projection = Eigen::Matrix3f::Identity();
        
        projection(0, 0) = 2.0f / viewWidth;
        projection(1, 1) = 2.0f / height;
        
        return projection;
    }
    
    void mouseLook(float deltaX, float deltaY) {
        float yaw = -deltaX * 0.001f;
        rotate(yaw);
    }

};

#endif