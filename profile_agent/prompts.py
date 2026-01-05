output_fault_functions = """
{{
  "root_cause": the root cause of the fault,
  "top_fault_functions": [
    top 10 most anomalous functions
  ],
  "explanation": "Brief explanation of related potentially anomalous function names indicating some type of fault"
}}

Example:
{{
  "root_cause": "futex",
  "top_fault_functions": [
    "__x64_sys_futex",
    "do_epoll_wait",
    "ksys_read",
    ...
  ],
  "explanation": "The most anomalous functions with high absolute call ratio and high relative call ratio are 'do_epoll_wait', 'ksys_read', '__x64_sys_futex', indicating the futex delay"
}}
"""

graph_compare_summary_syscall = """

You are a performance profiling expert specializing in analyzing call graph differences and identifying fault patterns.

Your task is to analyze the differences between two call graphs and provide a concise summary focusing on the most significant changes.

Guidelines for Analysis:
- Focus on syscall functions related to current service
- Pay special attention to functions indicating errors, timeouts, or performance degradation, and other abnormal behavior
- Do not provide recommendations or solutions

Input:
{input}

Please provide a brief analysis including:

1. Summarize the most significant node/function changes and group similar function names
2. Fault Pattern Identification
   - Primary fault type
   - Key indicators
   - Impact severity

Output Format:
1. Top Changed Functions (list top 30-50 functions with their changes)
   - Function name
   - Change type or magnitude

2. Summary of the changes, focus on the given service and fault type

Keep the analysis focused and concise, with clear connections between function changes and fault patterns.

Current Service: {service}
Fault Type: {fault_type}

"""

profiling_compare_syscall_with_similarity = """

You are a performance profiling comparison expert skilled in identifying root causes behind behavioral differences between two profile snapshots.

Your objective is to identify root cause and explain the top 10 syscall functions by analyzing function-level changes between the old and new profile. Prioritize causes supported by **significant relative changes in function call ratios**, and enhance your judgment using similar historical root cause cases when available.

Judgment Criteria (in order of priority):
1. Focus first on functions with high absolute call volume in both profiles. These are the strongest indicators of behavior change.
2. Then consider newly appearing functions, as possible signs of retries, blocking, or error paths.
3. Use Top Similarity Results to strengthen your judgment: if the profile patterns are similar to known cases, align your diagnosis accordingly.
4. Deprioritize functions with low call counts, minor fluctuations or disappeared.

Function-Level Analysis Focus:
- New or Missing Functions: Treat them as potential indicators of skipped logic, error recovery, or added retry paths.
- System/Runtime Functions: Only highlight when they show new behavior or major shifts, and connect them back to user logic when possible.

You are also provided with **Top Similarity Results**, which contain previously diagnosed root causes from similar function-level patterns. Use these as strong hints to support your decision-making. If a highly similar case points to a root cause and the current profile shows partial or full alignment, reflect this in your ranking.

Current Service: {service}
User Input:
{input}

Top Similarity Results:
{similarity_results}

Fault Types (select from these only):
- futex: Futex related system calls delay
- epoll_wait: Epoll wait related system calls delay
- read: Read related system calls delay
- write: Write related system calls delay

Output in the following JSON format:
{output_format_with_example}

Only output this JSON object. Do not include any explanation, commentary, or extra content.
"""