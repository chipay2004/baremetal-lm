#include "tensor.hpp"

#include <ostream>
#include <sstream>
#include <stdexcept>

namespace bm {

Shape::Shape(std::span<const std::size_t> dims) {
    if (dims.size() > kMaxRank) {
        std::string msg = "shape of rank " + std::to_string(dims.size()) + " is not supported (max " +
                          std::to_string(kMaxRank) + "): [";
        for (std::size_t i = 0; i < dims.size(); ++i) msg += (i ? ", " : "") + std::to_string(dims[i]);
        throw std::invalid_argument(msg + "]");
    }
    rank_ = dims.size();
    for (std::size_t i = 0; i < rank_; ++i) dims_[i] = dims[i];
}

std::ostream& operator<<(std::ostream& os, const Shape& shape) {
    os << '[';
    for (std::size_t i = 0; i < shape.rank(); ++i) os << (i ? ", " : "") << shape[i];
    return os << ']';
}

std::string to_string(const Shape& shape) {
    std::ostringstream os;
    os << shape;
    return os.str();
}

namespace detail {
void throw_reshape_error(const Shape& from, const Shape& to) {
    throw std::invalid_argument("cannot reshape " + to_string(from) + " (" + std::to_string(from.numel()) +
                                " elements) to " + to_string(to) + " (" + std::to_string(to.numel()) + " elements)");
}
}  // namespace detail

Tensor::Tensor(Shape shape, std::vector<float> data) : shape_(shape), data_(std::move(data)) {
    if (data_.size() != shape_.numel()) {
        throw std::invalid_argument("tensor of shape " + to_string(shape_) + " needs " +
                                    std::to_string(shape_.numel()) + " elements, got " + std::to_string(data_.size()));
    }
}

}  // namespace bm
