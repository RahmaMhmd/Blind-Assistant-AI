import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'models.dart';

Map<String, dynamic> decodeJsonBytes(Uint8List bytes) {
  return jsonDecode(utf8.decode(bytes)) as Map<String, dynamic>;
}

Map<String, dynamic> decodeJsonFile(String path) {
  final bytes = File(path).readAsBytesSync();
  return decodeJsonBytes(bytes);
}

List<IntentConfig> parseCommandsConfig(Map<String, dynamic> json) {
  final defaults = (json['defaults'] as Map<String, dynamic>?) ?? const {};
  final rawList = json['intents'] as List<dynamic>;
  return rawList.map((dynamic item) {
    final merged = <String, dynamic>{
      ...defaults,
      ...(item as Map<String, dynamic>),
    };
    return IntentConfig.fromJson(merged);
  }).toList(growable: false);
}

Map<String, String> parseStringMap(Map<String, dynamic> json) {
  return json.map((String k, dynamic v) => MapEntry(k, v as String));
}

Map<String, Set<String>> parseReplySets(
  Map<String, dynamic> json,
  String Function(String) normalizeText,
) {
  return json.map((String key, dynamic values) {
    final words = (values as List<dynamic>)
        .map((dynamic w) => normalizeText(w as String))
        .toSet();
    return MapEntry(key, words);
  });
}
