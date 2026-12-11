import 'dart:io';

import 'package:voice_intents/voice_intents.dart';

import '../test/csv_util.dart';

double percentile(List<int> sorted, double q) {
  final pos = (sorted.length - 1) * q;
  final lo = pos.floor();
  final hi = pos.ceil();
  if (lo == hi) return sorted[lo].toDouble();
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

void main(List<String> args) {
  if (args.length < 2) {
    stderr.writeln('Usage: dart run bin/bench.dart <model.json> <csv_path> [rounds]');
    exit(2);
  }
  final modelPath = args[0];
  final csvPath = args[1];
  final rounds = args.length >= 3 ? int.parse(args[2]) : 20;

  final loadWatch = Stopwatch()..start();
  final engine = VoiceIntentEngine.fromFile(modelPath);
  loadWatch.stop();

  final rows = readCsvRows(csvPath);
  final texts = rows
      .where((Map<String, String> r) => !r.containsKey('mode') || r['mode'] == 'vad')
      .map((Map<String, String> r) => r['asr_text'] ?? '')
      .toList(growable: false);

  for (final text in texts) {
    engine.decide(text);
  }

  final samplesUs = <int>[];
  final watch = Stopwatch();
  for (var round = 0; round < rounds; round++) {
    for (final text in texts) {
      watch
        ..reset()
        ..start();
      engine.decide(text);
      watch.stop();
      samplesUs.add(watch.elapsedMicroseconds);
    }
  }
  samplesUs.sort();
  final medUs = percentile(samplesUs, 0.50);
  final p95Us = percentile(samplesUs, 0.95);
  stdout.writeln(
    'load_ms=${(loadWatch.elapsedMicroseconds / 1000).toStringAsFixed(2)} '
    'texts=${texts.length} samples=${samplesUs.length} '
    'median_us=${medUs.toStringAsFixed(1)} (${(medUs / 1000).toStringAsFixed(4)} ms) '
    'p95_us=${p95Us.toStringAsFixed(1)} (${(p95Us / 1000).toStringAsFixed(4)} ms)',
  );
}
