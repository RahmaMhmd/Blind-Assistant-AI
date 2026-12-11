import 'dart:convert';
import 'dart:io';

import 'package:test/test.dart';
import 'package:voice_intents/voice_intents.dart';

import 'csv_util.dart';

Future<List<Map<String, dynamic>>> runPythonOnTexts(List<String> texts) async {
  final script = [
    'import json, sys',
    'from voice_intents.engine import Engine',
    'from voice_intents.files import read_json',
    'engine = Engine(read_json("build/model.json"))',
    'texts = json.loads(sys.stdin.read())',
    'out = [engine.decide(t)._asdict() for t in texts]',
    'print(json.dumps(out, ensure_ascii=False))',
  ].join('\n');
  final proc = await Process.start(
    'python3',
    <String>['-c', script],
    workingDirectory: '../..',
  );
  proc.stdin.write(jsonEncode(texts));
  await proc.stdin.close();
  final stdoutText = await proc.stdout.transform(utf8.decoder).join();
  final stderrText = await proc.stderr.transform(utf8.decoder).join();
  final code = await proc.exitCode;
  if (code != 0) {
    throw StateError('python parity failed ($code): $stderrText');
  }
  return (jsonDecode(stdoutText) as List<dynamic>)
      .cast<Map<String, dynamic>>();
}

void main() {
  final engine = VoiceIntentEngine.fromFile('../../build/model.json');

  test('matches Python on every VAD row of validation_S01_r3.csv', () {
    final rows = readCsvRows('../../reports/validation_S01_r3.csv')
        .where((Map<String, String> r) => r['mode'] == 'vad')
        .toList(growable: false);
    expect(rows, isNotEmpty);

    for (final row in rows) {
      final d = engine.decide(row['asr_text'] ?? '');
      final id = '${row['id']}/${row['source']}/${row['snr']}';
      expect(d.status, equals(row['status']), reason: 'status $id');
      expect(d.reason, equals(row['reason']), reason: 'reason $id');
      expect(d.intent, equals(row['pred_intent']), reason: 'intent $id');
      expect(
        (d.score - double.parse(row['score']!)).abs(),
        lessThanOrEqualTo(1e-4),
        reason: 'score $id',
      );
      expect(
        (d.margin - double.parse(row['margin']!)).abs(),
        lessThanOrEqualTo(1e-4),
        reason: 'margin $id',
      );
    }
  });

  test('matches Python on every row of phone_S01_trim_ms01.csv', () async {
    final rows = readCsvRows('../../reports/phone_S01_trim_ms01.csv');
    expect(rows, isNotEmpty);
    final texts = rows.map((Map<String, String> r) => r['asr_text'] ?? '').toList();
    final pyDecisions = await runPythonOnTexts(texts);

    for (var i = 0; i < rows.length; i++) {
      final d = engine.decide(texts[i]);
      final py = pyDecisions[i];
      final id = rows[i]['id'];
      expect(d.status, equals(py['status']), reason: 'status $id');
      expect(d.reason, equals(py['reason']), reason: 'reason $id');
      expect(d.intent, equals(py['intent']), reason: 'intent $id');
      expect(d.runnerUp, equals(py['runner_up']), reason: 'runner_up $id');
      expect(d.slots, equals(py['slots']), reason: 'slots $id');
      expect(d.text, equals(py['text']), reason: 'text $id');
      expect((d.score - (py['score'] as num).toDouble()).abs(), lessThanOrEqualTo(1e-5));
      expect((d.margin - (py['margin'] as num).toDouble()).abs(), lessThanOrEqualTo(1e-5));
    }
  });
}
