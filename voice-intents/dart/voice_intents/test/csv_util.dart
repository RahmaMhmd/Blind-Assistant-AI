import 'dart:convert';
import 'dart:io';

List<Map<String, String>> readCsvRows(String path) {
  var content = utf8.decode(File(path).readAsBytesSync());
  if (content.startsWith('\uFEFF')) {
    content = content.substring(1);
  }
  final lines = const LineSplitter().convert(content);
  if (lines.isEmpty) return const <Map<String, String>>[];
  final headers = parseCsvLine(lines.first);
  final rows = <Map<String, String>>[];
  for (var i = 1; i < lines.length; i++) {
    if (lines[i].isEmpty) continue;
    final fields = parseCsvLine(lines[i]);
    final map = <String, String>{};
    for (var j = 0; j < headers.length && j < fields.length; j++) {
      map[headers[j]] = fields[j];
    }
    rows.add(map);
  }
  return rows;
}

List<String> parseCsvLine(String line) {
  final out = <String>[];
  final buf = StringBuffer();
  var inQuotes = false;
  for (var i = 0; i < line.length; i++) {
    final ch = line[i];
    if (inQuotes) {
      if (ch == '"' && i + 1 < line.length && line[i + 1] == '"') {
        buf.write('"');
        i++;
      } else if (ch == '"') {
        inQuotes = false;
      } else {
        buf.write(ch);
      }
    } else if (ch == '"') {
      inQuotes = true;
    } else if (ch == ',') {
      out.add(buf.toString());
      buf.clear();
    } else {
      buf.write(ch);
    }
  }
  out.add(buf.toString());
  return out;
}
