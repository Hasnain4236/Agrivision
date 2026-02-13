import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import '../services/server_config.dart';

/// Settings screen where the farmer can configure the backend server URL.
/// Includes a "Test Connection" button.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late TextEditingController _urlController;
  bool _testing = false;
  String? _testResult;
  bool _changed = false;

  @override
  void initState() {
    super.initState();
    _urlController = TextEditingController(text: ServerConfig.instance.serverUrl);
  }

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> _testConnection() async {
    setState(() { _testing = true; _testResult = null; });
    final url = _urlController.text.trim();
    try {
      final response = await http
          .get(Uri.parse('$url/api/v1/health'))
          .timeout(const Duration(seconds: 8));
      if (response.statusCode == 200) {
        setState(() => _testResult = '✅ Connected! Server is healthy.');
      } else {
        setState(() => _testResult = '⚠️ Server responded with ${response.statusCode}');
      }
    } catch (e) {
      setState(() => _testResult = '❌ Could not connect: ${e.toString().split(":").first}');
    } finally {
      setState(() => _testing = false);
    }
  }

  Future<void> _save() async {
    final url = _urlController.text.trim();
    if (url.isEmpty) return;
    await ServerConfig.instance.setUrl(url);
    _changed = true;
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Server URL saved ✅'), duration: Duration(seconds: 2)),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: true,
      onPopInvokedWithResult: (didPop, _) {
        if (didPop) Navigator.of(context).maybePop(_changed);
      },
      child: Scaffold(
        appBar: AppBar(
          title: const Text('⚙️ Settings'),
          leading: IconButton(
            icon: const Icon(Icons.arrow_back),
            onPressed: () => Navigator.pop(context, _changed),
          ),
        ),
        body: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            // Header
            const Text(
              'Server Connection',
              style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            Text(
              'Enter the address of your AgriVision server. '
              'Your phone and computer must be on the same WiFi.',
              style: TextStyle(color: Colors.grey.shade600, fontSize: 14),
            ),
            const SizedBox(height: 20),

            // URL input
            TextField(
              controller: _urlController,
              keyboardType: TextInputType.url,
              decoration: InputDecoration(
                labelText: 'Server URL',
                hintText: 'http://192.168.1.100:8000',
                prefixIcon: const Icon(Icons.link),
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
                suffixIcon: IconButton(
                  icon: const Icon(Icons.clear),
                  onPressed: () => _urlController.clear(),
                ),
              ),
            ),
            const SizedBox(height: 16),

            // Buttons
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _testing ? null : _testConnection,
                    icon: _testing
                        ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                        : const Icon(Icons.wifi_find),
                    label: Text(_testing ? 'Testing...' : 'Test Connection'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _save,
                    icon: const Icon(Icons.save),
                    label: const Text('Save'),
                    style: FilledButton.styleFrom(
                      backgroundColor: const Color(0xFF16a34a),
                    ),
                  ),
                ),
              ],
            ),

            // Test result
            if (_testResult != null) ...[
              const SizedBox(height: 16),
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: _testResult!.startsWith('✅')
                      ? Colors.green.shade50
                      : _testResult!.startsWith('⚠️')
                          ? Colors.orange.shade50
                          : Colors.red.shade50,
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Text(_testResult!, style: const TextStyle(fontSize: 14)),
              ),
            ],

            const SizedBox(height: 32),
            const Divider(),
            const SizedBox(height: 16),

            // Quick presets
            const Text('Quick Presets', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 16)),
            const SizedBox(height: 12),
            _presetTile('Android Emulator → localhost', 'http://10.0.2.2:8000'),
            _presetTile('Same device', 'http://127.0.0.1:8000'),
            _presetTile('Common LAN IP', 'http://192.168.1.100:8000'),

            const SizedBox(height: 32),

            // About
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('🌱 AgriVision Mobile', style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16)),
                    const SizedBox(height: 4),
                    Text('Version 2.0.0', style: TextStyle(color: Colors.grey.shade600)),
                    const SizedBox(height: 8),
                    Text(
                      'AI-powered crop disease detection and soil analysis for farmers worldwide.',
                      style: TextStyle(color: Colors.grey.shade600, fontSize: 13),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _presetTile(String name, String url) {
    return ListTile(
      dense: true,
      title: Text(name, style: const TextStyle(fontSize: 14)),
      subtitle: Text(url, style: TextStyle(fontFamily: 'monospace', fontSize: 12, color: Colors.grey.shade600)),
      trailing: const Icon(Icons.chevron_right, size: 18),
      onTap: () {
        _urlController.text = url;
      },
    );
  }
}
