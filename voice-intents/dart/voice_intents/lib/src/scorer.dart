import 'dart:math' as math;
import 'dart:typed_data';

import 'features.dart';
import 'models.dart';

class TfidfScorer {
  TfidfScorer({
    required this.ids,
    required this.features,
    required this.bias,
    required this.idf,
    required this.weights,
  });

  factory TfidfScorer.fromModelJson(Map<String, dynamic> model) {
    final ids = (model['intents'] as List<dynamic>)
        .map((dynamic item) => (item as Map<String, dynamic>)['id'] as String)
        .toList(growable: false);
    final features = FeatureConfig.fromJson(
      model['features'] as Map<String, dynamic>,
    );
    final rawBias = model['bias'] as List<dynamic>;
    final bias = Float64List(rawBias.length);
    for (var i = 0; i < rawBias.length; i++) {
      bias[i] = (rawBias[i] as num).toDouble();
    }
    final rawGrams = model['grams'] as Map<String, dynamic>;
    final idf = <String, double>{};
    final weights = <String, Float64List>{};
    for (final entry in rawGrams.entries) {
      final row = entry.value as List<dynamic>;
      idf[entry.key] = (row[0] as num).toDouble();
      final w = Float64List(row.length - 1);
      for (var i = 1; i < row.length; i++) {
        w[i - 1] = (row[i] as num).toDouble();
      }
      weights[entry.key] = w;
    }
    return TfidfScorer(
      ids: ids,
      features: features,
      bias: bias,
      idf: idf,
      weights: weights,
    );
  }

  final List<String> ids;
  final FeatureConfig features;
  final Float64List bias;
  final Map<String, double> idf;
  final Map<String, Float64List> weights;

  Map<String, double> vector(String text) {
    final counts = countKnownNgrams(text, features, idf);
    if (counts.isEmpty) return const <String, double>{};
    final weighted = <String, double>{};
    var sumSq = 0.0;
    for (final entry in counts.entries) {
      final tf = features.sublinearTf
          ? (1.0 + math.log(entry.value))
          : entry.value.toDouble();
      final val = tf * idf[entry.key]!;
      weighted[entry.key] = val;
      sumSq += val * val;
    }
    if (sumSq == 0.0) return const <String, double>{};
    final norm = math.sqrt(sumSq);
    return weighted.map((String k, double v) => MapEntry(k, v / norm));
  }

  Map<String, double> probabilities(String text) {
    final vec = vector(text);
    if (vec.isEmpty) {
      final uniform = 1.0 / ids.length;
      return <String, double>{for (final id in ids) id: uniform};
    }
    final logits = Float64List.fromList(bias);
    for (final entry in vec.entries) {
      final w = weights[entry.key]!;
      final v = entry.value;
      for (var i = 0; i < w.length; i++) {
        logits[i] += v * w[i];
      }
    }
    final probs = softmax(logits);
    return <String, double>{for (var i = 0; i < ids.length; i++) ids[i]: probs[i]};
  }
}
