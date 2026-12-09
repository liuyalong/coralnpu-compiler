#in = affine_map<(d0, d1) -> (d1, d0)>
#bias = affine_map<(d0, d1) -> (d0)>
#out = affine_map<(d0, d1) -> (d0)>
module {
  func.func public @main(%arg0: tensor<49x1280xf32>, %arg1: tensor<1280xf32>) -> tensor<1280xf32> {
    %c0 = arith.constant 0.000000e+00 : f32
    %c6 = arith.constant 6.000000e+00 : f32
    %scale = arith.constant 0.999500393 : f32
    %0 = tensor.empty() : tensor<1280xf32>
    %fill = linalg.fill ins(%c0 : f32) outs(%0 : tensor<1280xf32>) -> tensor<1280xf32>
    %1 = linalg.generic {indexing_maps = [#in, #bias, #out], iterator_types = ["parallel", "reduction"]} ins(%arg0, %arg1 : tensor<49x1280xf32>, tensor<1280xf32>) outs(%fill : tensor<1280xf32>) {
    ^bb0(%in: f32, %b: f32, %out: f32):
      %2 = arith.mulf %in, %scale : f32
      %3 = arith.addf %2, %b : f32
      %4 = arith.maximumf %3, %c0 : f32
      %5 = arith.minimumf %4, %c6 : f32
      %6 = arith.addf %out, %5 : f32
      linalg.yield %6 : f32
    } -> tensor<1280xf32>
    return %1 : tensor<1280xf32>
  }
}
