import 'package:shared_preferences/shared_preferences.dart';

/// Manages the backend server URL.
/// Defaults to the machine's local IP so the phone can reach it over WiFi.
class ServerConfig {
  ServerConfig._();
  static final ServerConfig instance = ServerConfig._();

  // Default: your dev machine IP on local network (change as needed)
  // 10.0.2.2 is for Android emulator → host machine localhost
  static const String _defaultUrl = 'http://10.0.2.2:8000';
  static const String _key = 'server_url';

  String _serverUrl = _defaultUrl;
  String get serverUrl => _serverUrl;

  Future<void> load() async {
    final prefs = await SharedPreferences.getInstance();
    _serverUrl = prefs.getString(_key) ?? _defaultUrl;
  }

  Future<void> setUrl(String url) async {
    _serverUrl = url.trimRight().replaceAll(RegExp(r'/+$'), '');
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_key, _serverUrl);
  }
}
