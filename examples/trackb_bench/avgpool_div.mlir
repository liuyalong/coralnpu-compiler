#id = affine_map<(d0) -> (d0)>
module {
  func.func public @main(%arg0: tensor<1280xf32>) -> tensor<1280xf32> {
    %divisor = arith.constant 4.900000e+01 : f32
    %0 = tensor.empty() : tensor<1280xf32>
    %1 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%arg0 : tensor<1280xf32>) outs(%0 : tensor<1280xf32>) {
    ^bb0(%in: f32, %out: f32):
      %2 = arith.divf %in, %divisor : f32
      linalg.yield %2 : f32
    } -> tensor<1280xf32>
    return %1 : tensor<1280xf32>
  }
}
