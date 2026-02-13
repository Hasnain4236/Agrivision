import 'package:http/http.dart' as http;
import 'dart:convert';

class ServerConnection {
  // Replace with your actual server IP or domain
  static const String defaultBaseUrl = 'http://192.168.1.100:8000';
  final String baseUrl;

  ServerConnection([String? url]) : baseUrl = url ?? defaultBaseUrl;

  Future<dynamic> getData(String endpoint) async {
    final url = Uri.parse('$baseUrl/$endpoint');
    final response = await http.get(url);
    if (response.statusCode == 200) {
      return json.decode(response.body);
    } else {
      throw Exception('Failed to load data: ${response.statusCode}');
    }
  }
}

// Example usage:
// final server = ServerConnection(); // Uses default URL
// server.getData('api/endpoint').then((data) => print(data));
//
// You can still override:
// final customServer = ServerConnection('http://your-other-server:port');
