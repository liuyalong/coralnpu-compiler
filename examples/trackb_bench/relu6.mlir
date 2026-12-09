#id = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func public @main(%arg0: tensor<12544x96xf32>) -> tensor<12544x96xf32> {
    %c0 = arith.constant 0.000000e+00 : f32
    %c6 = arith.constant 6.000000e+00 : f32
    %0 = tensor.empty() : tensor<12544x96xf32>
    %1 = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<12544x96xf32>) outs(%0 : tensor<12544x96xf32>) {
    ^bb0(%in: f32, %out: f32):
      %2 = arith.maximumf %in, %c0 : f32
      %3 = arith.minimumf %2, %c6 : f32
      linalg.yield %3 : f32
    } -> tensor<12544x96xf32>
    return %1 : tensor<12544x96xf32>
  }
}
