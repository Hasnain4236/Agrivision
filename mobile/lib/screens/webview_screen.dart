import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:webview_flutter/webview_flutter.dart';
import 'package:webview_flutter_android/webview_flutter_android.dart';
import '../services/server_config.dart';
import 'settings_screen.dart';

/// Main screen — a full-screen WebView that loads the AgriVision frontend
/// served by the FastAPI backend.
///
/// Handles:
///  - Camera permission (for crop scanning)
///  - Microphone permission (for voice chat)
///  - File chooser (for gallery photo upload)
///  - Geolocation (for soil map)
///  - Offline error state with retry & settings
class WebViewScreen extends StatefulWidget {
  const WebViewScreen({super.key});

  @override
  State<WebViewScreen> createState() => _WebViewScreenState();
}

class _WebViewScreenState extends State<WebViewScreen> {
  late final WebViewController _controller;
  bool _isLoading = true;
  bool _hasError = false;
  String _errorMessage = '';
  int _loadProgress = 0;

  @override
  void initState() {
    super.initState();
    _requestPermissions().then((_) => _initWebView());
  }

  /// Request camera, microphone, and location permissions up-front so the
  /// WebView's HTML pages can use them immediately.
  Future<void> _requestPermissions() async {
    await [
      Permission.camera,
      Permission.microphone,
      Permission.location,
    ].request();
  }

  void _initWebView() {
    _controller = WebViewController()
      ..setJavaScriptMode(JavaScriptMode.unrestricted)
      ..setNavigationDelegate(NavigationDelegate(
        onPageStarted: (_) {
          if (mounted) setState(() { _isLoading = true; _hasError = false; });
        },
        onProgress: (progress) {
          if (mounted) setState(() => _loadProgress = progress);
        },
        onPageFinished: (_) {
          if (mounted) setState(() => _isLoading = false);
        },
        onWebResourceError: (error) {
          // Only treat main-frame errors as fatal
          if (error.isForMainFrame ?? true) {
            if (mounted) {
              setState(() {
                _hasError = true;
                _isLoading = false;
                _errorMessage = error.description;
              });
            }
          }
        },
        onHttpError: (error) {
          // Log but don't block — sub-resource 4xx/5xx shouldn't kill the UI
          debugPrint('HTTP error ${error.response?.statusCode} on ${error.request?.uri}');
        },
      ))
      ..setUserAgent('AgriVision-Mobile/2.0')
      ..enableZoom(false);

    // ── Android-specific: grant camera/mic inside WebView ──
    final platform = _controller.platform;
    if (platform is AndroidWebViewController) {
      // Grant WebView permissions (camera + mic) when the web page requests
      platform.setOnPlatformPermissionRequest((request) {
        request.grant();
      });
    }

    _loadApp();
  }

  void _loadApp() {
    final url = ServerConfig.instance.serverUrl;
    setState(() { _hasError = false; _isLoading = true; });
    _controller.loadRequest(Uri.parse(url));
  }

  Future<void> _openSettings() async {
    final changed = await Navigator.push<bool>(
      context,
      MaterialPageRoute(builder: (_) => const SettingsScreen()),
    );
    if (changed == true) _loadApp();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: Stack(
          children: [
            // WebView (always in the tree so it stays alive)
            Offstage(
              offstage: _hasError,
              child: WebViewWidget(controller: _controller),
            ),

            // Error state
            if (_hasError) _buildErrorView(),

            // Loading bar
            if (_isLoading && !_hasError)
              Positioned(
                top: 0, left: 0, right: 0,
                child: LinearProgressIndicator(
                  value: _loadProgress / 100,
                  backgroundColor: Colors.green.shade100,
                  valueColor: AlwaysStoppedAnimation(Colors.green.shade700),
                  minHeight: 3,
                ),
              ),

            // Floating settings gear (top-right, semi-transparent)
            Positioned(
              top: 8, right: 8,
              child: Material(
                color: Colors.transparent,
                child: InkWell(
                  borderRadius: BorderRadius.circular(20),
                  onTap: _openSettings,
                  child: Container(
                    padding: const EdgeInsets.all(8),
                    decoration: BoxDecoration(
                      color: Colors.black.withOpacity(0.25),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: const Icon(Icons.settings, color: Colors.white, size: 20),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildErrorView() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(Icons.wifi_off, size: 80, color: Colors.orange.shade400),
            const SizedBox(height: 24),
            const Text(
              'Can\'t reach AgriVision server 🌾',
              style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 12),
            Text(
              'Make sure:\n'
              '• Your phone and computer are on the same WiFi\n'
              '• The server is running on your computer\n'
              '• The server URL is correct',
              style: TextStyle(fontSize: 14, color: Colors.grey.shade600, height: 1.6),
              textAlign: TextAlign.left,
            ),
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
              decoration: BoxDecoration(
                color: Colors.grey.shade100,
                borderRadius: BorderRadius.circular(8),
              ),
              child: Text(
                ServerConfig.instance.serverUrl,
                style: TextStyle(fontSize: 13, color: Colors.grey.shade700, fontFamily: 'monospace'),
              ),
            ),
            if (_errorMessage.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                _errorMessage,
                style: TextStyle(fontSize: 11, color: Colors.red.shade400),
                textAlign: TextAlign.center,
              ),
            ],
            const SizedBox(height: 32),
            FilledButton.icon(
              onPressed: _loadApp,
              icon: const Icon(Icons.refresh),
              label: const Text('Try Again'),
              style: FilledButton.styleFrom(
                backgroundColor: const Color(0xFF16a34a),
                padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 14),
              ),
            ),
            const SizedBox(height: 12),
            OutlinedButton.icon(
              onPressed: _openSettings,
              icon: const Icon(Icons.settings),
              label: const Text('Change Server URL'),
            ),
          ],
        ),
      ),
    );
  }
}
