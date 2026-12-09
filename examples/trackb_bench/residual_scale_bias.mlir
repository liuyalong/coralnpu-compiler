#id = affine_map<(d0, d1) -> (d0, d1)>
#bias = affine_map<(d0, d1) -> (d1)>
module {
  func.func public @main(%arg0: tensor<12544x96xf32>, %arg1: tensor<12544x96xf32>, %arg2: tensor<96xf32>) -> tensor<12544x96xf32> {
    %scale = arith.constant 0.999500393 : f32
    %0 = tensor.empty() : tensor<12544x96xf32>
    %1 = linalg.generic {indexing_maps = [#id, #id, #bias, #id], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1, %arg2 : tensor<12544x96xf32>, tensor<12544x96xf32>, tensor<96xf32>) outs(%0 : tensor<12544x96xf32>) {
    ^bb0(%res: f32, %x: f32, %b: f32, %out: f32):
      %2 = arith.mulf %x, %scale : f32
      %3 = arith.addf %2, %b : f32
      %4 = arith.addf %res, %3 : f32
      linalg.yield %4 : f32
    } -> tensor<12544x96xf32>
    return %1 : tensor<12544x96xf32>
  }
}
