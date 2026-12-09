#id = affine_map<(d0, d1) -> (d0, d1)>
#bias = affine_map<(d0, d1) -> (d1)>
module {
  func.func public @main(%arg0: tensor<12544x96xf32>, %arg1: tensor<96xf32>) -> tensor<12544x96xf32> {
    %scale = arith.constant 0.999500393 : f32
    %c0 = arith.constant 0.000000e+00 : f32
    %c6 = arith.constant 6.000000e+00 : f32
    %0 = tensor.empty() : tensor<12544x96xf32>
    %1 = linalg.generic {indexing_maps = [#id, #bias, #id], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<12544x96xf32>, tensor<96xf32>) outs(%0 : tensor<12544x96xf32>) {
    ^bb0(%x: f32, %b: f32, %out: f32):
      %2 = arith.mulf %x, %scale : f32
      %3 = arith.addf %2, %b : f32
      %4 = arith.maximumf %3, %c0 : f32
      %5 = arith.minimumf %4, %c6 : f32
      linalg.yield %5 : f32
    } -> tensor<12544x96xf32>
    return %1 : tensor<12544x96xf32>
  }
}
