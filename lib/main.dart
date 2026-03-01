import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: JobSuccessScreen(),
    );
  }
}

class JobSuccessScreen extends StatefulWidget {
  const JobSuccessScreen({super.key});

  @override
  State<JobSuccessScreen> createState() => _JobSuccessScreenState();
}

class _JobSuccessScreenState extends State<JobSuccessScreen> {
  Interpreter? _interpreter;
  bool _loadingModel = true;

  // Dropdown options user sees
  final List<String> jobRoles = [
    'AI Research Intern',
    'Backend Developer',
    'Data Analyst',
    'Data Scientist',
    'Frontend Developer',
    'ML Engineer',
    'Software Engineer',
  ];

  final List<String> jobTypes = [
    'Contract',
    'Full-time',
    'Internship',
    'Remote',
  ];

  final List<String> platforms = [
    'Company Website',
    'Indeed',
    'LinkedIn',
    'Naukri',
    'Referral',
  ];

  String? _selectedRole;
  String? _selectedType;
  String? _selectedPlatform;

  final _salaryCtrl = TextEditingController(text: '85000');
  final _expCtrl = TextEditingController(text: '2');
  final _monthCtrl = TextEditingController(text: '3');

  double? _prob;
  int? _label;
  String? _error;

  static const double bestThreshold = 0.53036577;

  // EXACT feature layout from Python
  static const List<String> oneHotOrder = [
    'job_role_AI Research Intern',
    'job_role_Backend Developer',
    'job_role_Data Analyst',
    'job_role_Data Scientist',
    'job_role_Frontend Developer',
    'job_role_ML Engineer',
    'job_role_Software Engineer',
    'job_type_Contract',
    'job_type_Full-time',
    'job_type_Internship',
    'job_type_Remote',
    'platform_Company Website',
    'platform_Indeed',
    'platform_LinkedIn',
    'platform_Naukri',
    'platform_Referral',
  ];

  // StandardScaler params from Python
  static const double salaryMean = 84541.2375;
  static const double expMean = 2.075;
  static const double monthMean = 2.395;

  static const double salaryStd = 35049.6803;
  static const double expStd = 1.43853224;
  static const double monthStd = 1.12204055;

  @override
  void initState() {
    super.initState();
    _selectedRole = jobRoles.first;
    _selectedType = jobTypes.first;
    _selectedPlatform = platforms.first;
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      final data =
      await rootBundle.load('assets/job_success_model.tflite');
      final bytes = data.buffer.asUint8List();
      _interpreter = await Interpreter.fromBuffer(bytes);
    } catch (e) {
      _error = 'Failed to load model: $e';
    } finally {
      if (mounted) {
        setState(() => _loadingModel = false);
      }
    }
  }

  // Build [one-hot(16), standardized salary, exp, month] => length 19
  List<double> _buildFeatures() {
    final oneHot = List<double>.filled(oneHotOrder.length, 0.0);

    for (int i = 0; i < oneHotOrder.length; i++) {
      final name = oneHotOrder[i];

      if (name.startsWith('job_role_')) {
        final roleName = name.replaceFirst('job_role_', '');
        if (_selectedRole == roleName) oneHot[i] = 1.0;
      } else if (name.startsWith('job_type_')) {
        final typeName = name.replaceFirst('job_type_', '');
        if (_selectedType == typeName) oneHot[i] = 1.0;
      } else if (name.startsWith('platform_')) {
        final platName = name.replaceFirst('platform_', '');
        if (_selectedPlatform == platName) oneHot[i] = 1.0;
      }
    }

    final salaryRaw = double.tryParse(_salaryCtrl.text.trim()) ?? 0.0;
    final expRaw = double.tryParse(_expCtrl.text.trim()) ?? 0.0;
    final monthRaw = double.tryParse(_monthCtrl.text.trim()) ?? 1.0;

    final salaryScaled = (salaryRaw - salaryMean) / salaryStd;
    final expScaled = (expRaw - expMean) / expStd;
    final monthScaled = (monthRaw - monthMean) / monthStd;

    final features = <double>[
      ...oneHot,
      salaryScaled,
      expScaled,
      monthScaled,
    ];

    // Safety: pad to 19 if needed (should already be 19)
    while (features.length < 19) {
      features.add(0.0);
    }

    return features;
  }

  Future<void> _predict() async {
    if (_interpreter == null) {
      setState(() => _error = 'Model not loaded');
      return;
    }

    setState(() {
      _error = null;
      _prob = null;
      _label = null;
    });

    try {
      final features = _buildFeatures();
      if (features.length != 19) {
        throw Exception('Feature length is ${features.length}, expected 19');
      }

      final input = [features]; // [1, 19]
      final output = List.filled(1 * 1, 0.0).reshape([1, 1]); // [1,1]

      _interpreter!.run(input, output);

      final prob = output[0][0] as double;
      final label = prob >= bestThreshold ? 1 : 0;

      setState(() {
        _prob = prob;
        _label = label;
      });
    } catch (e) {
      setState(() => _error = 'Predict error: $e');
    }
  }

  @override
  void dispose() {
    _interpreter?.close();
    _salaryCtrl.dispose();
    _expCtrl.dispose();
    _monthCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_loadingModel) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Job Success Predictor (On-device)'),
      ),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (_error != null) ...[
                Text(
                  _error!,
                  style: const TextStyle(color: Colors.red),
                ),
                const SizedBox(height: 8),
              ],
              const Text('Job Role'),
              DropdownButton<String>(
                value: _selectedRole,
                isExpanded: true,
                items: jobRoles
                    .map((r) => DropdownMenuItem(
                  value: r,
                  child: Text(r),
                ))
                    .toList(),
                onChanged: (v) => setState(() => _selectedRole = v),
              ),
              const SizedBox(height: 8),
              const Text('Job Type'),
              DropdownButton<String>(
                value: _selectedType,
                isExpanded: true,
                items: jobTypes
                    .map((r) => DropdownMenuItem(
                  value: r,
                  child: Text(r),
                ))
                    .toList(),
                onChanged: (v) => setState(() => _selectedType = v),
              ),
              const SizedBox(height: 8),
              const Text('Platform'),
              DropdownButton<String>(
                value: _selectedPlatform,
                isExpanded: true,
                items: platforms
                    .map((r) => DropdownMenuItem(
                  value: r,
                  child: Text(r),
                ))
                    .toList(),
                onChanged: (v) => setState(() => _selectedPlatform = v),
              ),
              const SizedBox(height: 8),
              TextField(
                controller: _salaryCtrl,
                decoration: const InputDecoration(
                  labelText: 'Salary Expectation',
                ),
                keyboardType: TextInputType.number,
              ),
              TextField(
                controller: _expCtrl,
                decoration: const InputDecoration(
                  labelText: 'Experience (years)',
                ),
                keyboardType: TextInputType.number,
              ),
              TextField(
                controller: _monthCtrl,
                decoration: const InputDecoration(
                  labelText: 'Application Month (1-12)',
                ),
                keyboardType: TextInputType.number,
              ),
              const SizedBox(height: 16),
              Center(
                child: ElevatedButton(
                  onPressed: _predict,
                  child: const Text('Predict'),
                ),
              ),
              const SizedBox(height: 16),
              if (_prob != null) ...[
                Text(
                  'Success probability: '
                      '${(_prob! * 100).toStringAsFixed(1)}%',
                  style: const TextStyle(fontSize: 18),
                ),
                Text(
                  'Prediction: '
                      '${_label == 1 ? 'Likely success' : 'Not likely'}',
                  style: const TextStyle(fontSize: 18),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
