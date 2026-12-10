import 'dart:math' as math;
import 'dart:typed_data';

import 'models.dart';

Map<String, int> countKnownNgrams(
  String text,
  FeatureConfig features,
  Map<String, double> vocabulary,
) {
  final padded = '${features.pad}$text${features.pad}';
  final runes = padded.runes.toList(growable: false);
  final top = math.min(features.ngramMax, runes.length);
  final counts = <String, int>{};
  for (var size = features.ngramMin; size <= top; size++) {
    final limit = runes.length - size;
    for (var start = 0; start <= limit; start++) {
      final gram = String.fromCharCodes(runes, start, start + size);
      if (vocabulary.containsKey(gram)) {
        counts[gram] = (counts[gram] ?? 0) + 1;
      }
    }
  }
  return counts;
}

Float64List softmax(Float64List logits) {
  var peak = logits[0];
  for (var i = 1; i < logits.length; i++) {
    if (logits[i] > peak) peak = logits[i];
  }
  final exps = Float64List(logits.length);
  var total = 0.0;
  for (var i = 0; i < logits.length; i++) {
    final e = math.exp(logits[i] - peak);
    exps[i] = e;
    total += e;
  }
  for (var i = 0; i < exps.length; i++) {
    exps[i] = exps[i] / total;
  }
  return exps;
}
