import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os
import sys
import subprocess
import glob
from sklearn.manifold import TSNE
from collections import Counter, defaultdict
from torch_geometric.data import Data
import torch.nn.functional as F
import google.pprof.profile_pb2 as pb

from utils import decompress, timestamp, decompress_all

class Pprof:
    """处理pprof数据类型的工具类"""

    @staticmethod
    def check_data(data_dir, debug=False):
        # 解压pprof.pb.gz文件
        decompress_all(data_dir)
        for filename in os.listdir(data_dir):
            if filename.endswith('.pb'):
                f = open(os.path.join(data_dir, filename), 'rb')
                if debug:
                    print(f"Checking {filename}")

                profile = pb.Profile()
                try:
                    profile.ParseFromString(f.read())
                except Exception as e:
                    if debug:
                        print(f"Error parsing {filename}: {e}, Removing.")
                    f.close()
                    os.remove(os.path.join(data_dir, filename))
                    continue

                if len(profile.sample) == 0:
                    f.close()
                    if debug:
                        print(f"Removing {filename}")
                    os.remove(os.path.join(data_dir, filename))
                else:
                    f.close()

    @staticmethod
    def parse_profile(profile_path):
        profile = pb.Profile()
        if profile_path.endswith('.gz'):
            decompress(profile_path)
            profile_path = profile_path[:-3]
        profile.ParseFromString(open(profile_path, "rb").read())
        return profile


    @staticmethod
    def list_functions(profile):
        '''列出pprof所有的函数名称'''
        res = set()
        num_sample = len(profile.sample)
        for sample in profile.sample:
            for i, location_id in enumerate(sample.location_id):
                location = profile.location[location_id - 1]
                assert location.id == location_id
                lines = location.line
                if len(lines) == 0:  # 不考虑没有line的情况（无法定位函数）
                    continue
        
                line = lines[-1]
                function = profile.function[line.function_id - 1]
                assert function.id == line.function_id
                res.add(profile.string_table[function.name])
        return res
    
    def get_filename_for_function(profile, func_name):
        for function in profile.function:
            name = profile.string_table[function.name]
            if name == func_name:
                filename_index = function.filename
                return profile.string_table[filename_index]
        return None  # 如果未找到函数名，返回 None
    
    def build_function_mapping(profile):
        mapping = {}
        for function in profile.function:
            name = profile.string_table[function.name]
            filename = profile.string_table[function.filename]
            mapping[name] = filename
        return mapping



    @staticmethod
    def list_sequence(profile, allowed_binaries={'[kernel.kallsyms]'}):
        '''
        列出pprof所有的函数调用序列，可选过滤binary
        :param allowed_binaries: None或set，若为set则只保留binary在集合中的函数
        '''
        res = []
        for sample in profile.sample:
            seq = []
            for location_id in sample.location_id:
                location = profile.location[location_id - 1]
                lines = location.line
                if len(lines) == 0:
                    continue
                mapping = profile.mapping[location.mapping_id - 1]
                binary = profile.string_table[mapping.filename]
                if allowed_binaries is not None and binary not in allowed_binaries:
                    continue
                for line in lines:
                    function = profile.function[line.function_id - 1]
                    seq.append(profile.string_table[function.name])
            if len(seq) == 0:
                continue
            seq = seq[::-1]
            res.append(seq)
        return res

    @staticmethod
    def list_unique_sequences(profile, allowed_binaries={'[kernel.kallsyms]'}):
        '''
        统计pprof中的所有唯一函数调用序列（从根到叶子的路径），可选过滤binary
        :param allowed_binaries: None或set，若为set则只保留binary在集合中的函数
        '''
        unique_seqs = set()
        for sample in profile.sample:
            seq = []
            for location_id in sample.location_id:
                location = profile.location[location_id - 1]
                lines = location.line
                if len(lines) == 0:
                    continue
                mapping = profile.mapping[location.mapping_id - 1]
                binary = profile.string_table[mapping.filename]
                if allowed_binaries is not None and binary not in allowed_binaries:
                    continue
                for line in lines:
                    function = profile.function[line.function_id - 1]
                    seq.append(profile.string_table[function.name])
            if len(seq) == 0:
                continue
            seq = tuple(seq[::-1])
            unique_seqs.add(seq)
        return [list(seq) for seq in unique_seqs]

    @staticmethod
    def list_leaf_nodes(profile, allowed_binaries={'[kernel.kallsyms]'}):
        '''
        列出pprof中的所有叶子节点
        :param allowed_binaries: None或set，若为set则只保留binary在集合中的函数
        '''
        res = set()
        for sample in profile.sample:
            if len(sample.location_id) == 0:
                continue
            location_id = sample.location_id[0]
            location = profile.location[location_id - 1]
            lines = location.line
            if len(lines) == 0:
                continue
            mapping = profile.mapping[location.mapping_id - 1]
            binary = profile.string_table[mapping.filename]
            if allowed_binaries is not None and binary not in allowed_binaries:
                continue
            line = lines[0]
            function = profile.function[line.function_id - 1]
            res.add(profile.string_table[function.name])
        return res
    

    @staticmethod
    def count(profile):
        '''
        统计pprof中的函数调用次数:
        1. 统计每个函数的cumulative调用次数
        2. 统计每个函数的flat调用次数
        return:
            counter: Counter对象，key为函数名，value为调用次数
            flat_counter: Counter对象，key为函数名，value为flat调用次数
        '''
        counter = Counter()
        flat_counter = Counter()
        min_count = sys.maxsize
        total_count = 0

        for sample in profile.sample:
            # 每个Sample的第一个值是CPU时间，根据Parca的采样频率计算调用次数
            count = sample.value[0]
            min_count = min(min_count, count)
            total_count += count

            for i, location_id in enumerate(sample.location_id):
                location = profile.location[location_id - 1]
                assert location.id == location_id
                lines = location.line
                if len(lines) == 0:  # 不考虑没有line的情况（无法定位函数）
                    continue
        
                for j, line in enumerate(lines):
                    function = profile.function[line.function_id - 1]
                    assert function.id == line.function_id
                    counter[profile.string_table[function.name]] += count
                    if i == 0 and j == 0:
                        flat_counter[profile.string_table[function.name]] += count

        # 归一化调用次数
        for func_name in counter:
            counter[func_name] //= min_count

        for func_name in flat_counter:
            flat_counter[func_name] //= min_count

        print(f"Total time in sample: {total_count / 1e9} seconds")
        return counter, flat_counter
    
    @staticmethod
    def count_sequence(profile):
        '''统计pprof中的函数调用次数'''
        counter = Counter()
        min_count = sys.maxsize
        total_count = 0

        for sample in profile.sample:
            # 每个Sample的第一个值是CPU时间，根据Parca的采样频率计算调用次数
            count = sample.value[0]
            min_count = min(min_count, count)
            total_count += count

            seq = []
            for i, location_id in enumerate(sample.location_id):
                location = profile.location[location_id - 1]
                assert location.id == location_id
                lines = location.line
                if len(lines) == 0:
                    continue
                for line in lines:
                    function = profile.function[line.function_id - 1]
                    assert function.id == line.function_id
                    seq.append(profile.string_table[function.name])
            seq = seq[::-1] # 调用序列是从后往前的
            seq_str = " -> ".join(seq)
            counter[seq_str] += count
        # 归一化调用次数
        for func_name in counter:
            counter[func_name] //= min_count
        print(f"Total time in sample: {total_count / 1e9} seconds")
        return counter


    @staticmethod
    def compare(new_prof_path, normal_prof_path, 
                show_new=True, show_normal=False, 
                show_both=False, show_significant=True,
                min_count=1,
                min_significance=1.0, min_abs_diff=5):
        '''比较两个pprof文件的函数调用次数
        
        参数:
            min_count: 只输出调用次数大于等于min_count的函数
            min_significance: 显著性阈值(综合考虑相对和绝对差异)
            min_abs_diff: 最小绝对差异阈值
        '''
        # 解析两个profile
        new_prof = Pprof.parse_profile(new_prof_path)
        normal_prof = Pprof.parse_profile(normal_prof_path)

        counter1, flat_counter1 = Pprof.count(new_prof)
        counter2, flat_counter2 = Pprof.count(normal_prof)

        # 合并统计信息
        combined_counter = Counter()
        only_in_profile1 = Counter()
        only_in_profile2 = Counter()
        significant_diffs = []

        # 合并 flat 统计信息
        combined_flat_counter = Counter()
        significant_flat_diffs = []

        # 计算共同调用和不同调用
        for func_name in set(counter1.keys()).union(counter2.keys()):
            count1 = counter1.get(func_name, 0)
            count2 = counter2.get(func_name, 0)
            combined_counter[func_name] = (count1, count2)
            
            if count1 > 0 and count2 == 0:
                only_in_profile1[func_name] = count1
            elif count2 > 0 and count1 == 0:
                only_in_profile2[func_name] = count2
            elif count1 > 0 and count2 > 0:
                # 计算差异显著性
                abs_diff = abs(count1 - count2)
                min_val = min(count1, count2)
                
                # 相对差异(防止除以零)
                rel_diff = abs_diff / (min_val + 1)
                # 绝对差异(考虑基数)
                abs_weight = min_val * 0.1  # 基数越大，允许的相对差异越小
                
                # 综合显著性分数
                significance = (rel_diff * min_val + abs_diff) / (min_val + 1)
                
                if (significance >= min_significance and 
                    abs_diff >= min_abs_diff):
                    significant_diffs.append((
                        significance,  # 用于排序
                        func_name,
                        count1,
                        count2,
                        rel_diff,
                    ))

        # 计算 flat 共同调用和不同调用
        for func_name in set(flat_counter1.keys()).union(flat_counter2.keys()):
            flat_count1 = flat_counter1.get(func_name, 0)
            flat_count2 = flat_counter2.get(func_name, 0)
            combined_flat_counter[func_name] = (flat_count1, flat_count2)

            if flat_count1 > 0 and flat_count2 > 0:
                # 计算 flat 差异显著性
                flat_abs_diff = abs(flat_count1 - flat_count2)
                flat_min_val = min(flat_count1, flat_count2)

                # 相对差异(防止除以零)
                flat_rel_diff = flat_abs_diff / (flat_min_val + 1)

                # 综合显著性分数
                flat_significance = (flat_rel_diff * flat_min_val + flat_abs_diff) / (flat_min_val + 1)

                if (flat_significance >= min_significance and
                    flat_abs_diff >= min_abs_diff):
                    significant_flat_diffs.append((
                        flat_significance,  # 用于排序
                        func_name,
                        flat_count1,
                        flat_count2,
                        flat_rel_diff,
                    ))

        output_text = ""
        
        # 显示显著差异
        if show_significant:
            output_text += "Significant differences (sorted by significance):\n"
            significant_diffs.sort(reverse=True)
            for item in significant_diffs:
                _, func_name, count1, count2, rel_diff = item
                output_text += (
                    f"{func_name} = {count1}/{count2} "
                    f"(rel: {rel_diff:.1f}x, abs: {count1 - count2})\n"
                )
            
            # 显示 Flat 显著差异 (Top 50)
            output_text += "\nFlat Significant differences (Top 50, sorted by significance):\n"
            significant_flat_diffs.sort(reverse=True)
            for i, item in enumerate(significant_flat_diffs):
                if i >= 50:
                    break
                _, func_name, flat_count1, flat_count2, flat_rel_diff = item
                output_text += (
                    f"{func_name} = {flat_count1}/{flat_count2} "
                    f"(rel: {flat_rel_diff:.1f}x, abs: {flat_count1 - flat_count2})\n"
                )

        if show_both:
            output_text += "\nFunctions in both:\n"
            for func_name, (count1, count2) in combined_counter.items():
                if count1 > 0 and count2 > 0:
                    output_text += f"{func_name} = {count1}/{count2}\n"

        if show_normal:
            output_text += "\nFunctions only in Profile normal:\n"
            for func_name, count in only_in_profile1.items():
                if count >= min_count:
                    output_text += f"{func_name} = {count}\n"

        if show_new:
            output_text += "\nFunctions only in Profile new:\n"
            for func_name, count in only_in_profile2.items():
                if count >= min_count:
                    output_text += f"{func_name} = {count}\n"

        return output_text
        
    def compare_sequence(new_prof_path, normal_prof_path, 
            show_new=True, show_normal=False, 
            show_both=False, show_significant=True,
            min_count=1,
            min_significance=1.0, min_abs_diff=5):
        '''比较两个pprof文件的函数调用序列
        
        参数:
            min_count: 只输出调用次数大于等于min_count的序列
            min_significance: 显著性阈值(综合考虑相对和绝对差异)
            min_abs_diff: 最小绝对差异阈值
        '''
        # 解析两个profile
        new_prof = Pprof.parse_profile(new_prof_path)
        normal_prof = Pprof.parse_profile(normal_prof_path)

        counter1 = Pprof.count_sequence(normal_prof)
        counter2 = Pprof.count_sequence(new_prof)

        # 合并统计信息
        combined_counter = Counter()
        only_in_profile1 = Counter()
        only_in_profile2 = Counter()
        significant_diffs = []

        # 计算共同调用和不同调用
        for seq_name in set(counter1.keys()).union(counter2.keys()):
            count1 = counter1.get(seq_name, 0)
            count2 = counter2.get(seq_name, 0)
            combined_counter[seq_name] = (count1, count2)
            
            if count1 > 0 and count2 == 0:
                only_in_profile1[seq_name] = count1
            elif count2 > 0 and count1 == 0:
                only_in_profile2[seq_name] = count2
            elif count1 > 0 and count2 > 0:
                # 计算差异显著性
                abs_diff = abs(count1 - count2)
                min_val = min(count1, count2)
                max_val = max(count1, count2)
                
                # 相对差异(防止除以零)
                rel_diff = abs_diff / (min_val + 1)
                
                # 综合显著性分数
                significance = (rel_diff * min_val + abs_diff) / (min_val + 1)
                
                if (significance >= min_significance and 
                    abs_diff >= min_abs_diff):
                    significant_diffs.append((
                        significance,  # 用于排序
                        seq_name,
                        count1,
                        count2,
                        rel_diff
                    ))

        output_text = ""
        
        # 显示显著差异
        if show_significant:
            output_text += "Significant differences (sorted by significance):\n"
            significant_diffs.sort(reverse=True) 
            for item in significant_diffs:
                _, seq_name, count1, count2, rel_diff = item
                output_text += (
                    f"{seq_name} = {count1}/{count2} "
                    f"(rel: {rel_diff:.1f}x, abs: {count1 - count2})\n"
                )

        if show_both:
            output_text += "\nSequences in both profiles:\n"
            for seq_name, (count1, count2) in combined_counter.items():
                if count1 > 0 and count2 > 0:
                    output_text += f"{seq_name} = {count1}/{count2}\n"

        if show_normal:
            output_text += "\nSequences only in Profile normal:\n"
            for seq_name, count in only_in_profile1.items():
                if count >= min_count:
                    output_text += f"{seq_name} = {count}\n"

        if show_new:
            output_text += "\nSequences only in Profile new:\n"
            for seq_name, count in only_in_profile2.items():
                if count >= min_count:
                    output_text += f"{seq_name} = {count}\n"

        return output_text

    @staticmethod
    def find_call_sequence_by_name(profile, target):
        '''
        通过输入的函数名在pprof中搜索对应的函数, 
        返回其对应的sample调用序列
        '''
        
        res = []
        sequence = Pprof.list_sequence(profile)
        for i, seq in enumerate(sequence):
            # 如果函数是序列函数的子串，则加入结果
            if any([target in func_name for func_name in seq]):
                res.append(seq)

        return res

    @staticmethod
    def search_func_name_in_pprof(profile, func_name):
        '''
        通过输入的函数名在pprof中搜索对应的函数, 
        返回其对应的list(sample_index, location_id, function_id)
        '''
        res = []
        for sample_idx, sample in enumerate(profile.sample):
            for loc_id_idx, loc_id in enumerate(sample.location_id):
                loc = profile.location[loc_id - 1]
                assert loc.id == loc_id

                lines = loc.line
                if len(lines) == 0: # 不考虑没有line的情况（无法定位函数）
                    continue
                
                for line in lines:
                    func = profile.function[line.function_id - 1]
                    assert func.id == line.function_id
                    if profile.string_table[func.name] == func_name:
                        res.append((sample_idx, loc_id_idx, line.function_id))

        return res
    
    
    @staticmethod
    def find_top_edges_by_rate(graph, top_n=10):
        '''
        从networkx图对象中找出top n个rate最高的边及其对应的节点调用，构成调用子图
        
        Args:
            graph: networkx.DiGraph对象，由build_call_graph构建的调用图
            top_n: 返回的边数量
            
        Returns:
            list: 包含(u_node, v_node, edge_data)元组的列表，按rate降序排序
        '''
        # 由于火焰图的特性，选取top的边所组成的图一定是连通的
        edges_with_rate = []
        for u, v, data in graph.edges(data=True):
            
            # 创建包含节点和边信息的元组
            edge_info = {
                'count': data['edge_attr'],
                'rate': data['rate'],

                'u_id': u,
                'u_name': graph.nodes[u]['name'],
                'u_count': graph.nodes[u]['x'],
                'u_rate': graph.nodes[u]['rate'],
                'u_filename': graph.nodes[u]['filename'],
                'u_line': graph.nodes[u]['line_number'],

                'v_id': v,
                'v_name': graph.nodes[v]['name'],
                'rate': data['rate'],
                'v_count': graph.nodes[v]['x'],
                'v_rate': graph.nodes[v]['rate'],
                'v_filename': graph.nodes[v]['filename'],
                'v_line': graph.nodes[v]['line_number'],
            }
                
            edges_with_rate.append(edge_info)
        
        # 按rate降序排序
        edges_with_rate.sort(key=lambda x: x['rate'], reverse=True)
        
        # 返回top n个边
        return edges_with_rate[:top_n]
    

    @staticmethod
    def find_top_call_chains_by_rate(graph, top_n=5, max_depth=10):
        '''
        从networkx图对象中提取top n个rate最大的调用链，并计算每层函数的rate
        
        Args:
            graph: networkx.DiGraph对象，由build_call_graph构建的调用图
            top_n: 返回的调用链数量
            max_depth: 调用链的最大深度
            
        Returns:
            list: 包含调用链信息的列表，每个调用链是一个字典，包含路径和每层的rate
        '''
        # 存储所有找到的调用链
        all_chains = []
        
        # 深度优先搜索函数
        def dfs(node_id, path, depth=0):
            # 如果达到最大深度，则停止递归
            if depth >= max_depth:
                return
            
            # 获取当前节点的所有子节点
            successors = list(graph.successors(node_id))
            
            # 如果没有子节点，则将当前路径添加到结果中
            if not successors:
                # 只有当路径长度大于1（不只是根节点）时才添加
                if len(path) > 1:
                    # 计算调用链的平均rate（所有节点rate之和除以链长度）
                    total_rate = sum(p['rate'] for p in path)
                    avg_rate = total_rate / len(path)
                    
                    # 创建调用链信息字典
                    chain_info = {
                        'path': path,
                        'rate': avg_rate,  # 使用平均rate作为调用链的rate
                        'nodes': []
                    }
                    
                    # 添加每个节点的详细信息
                    for p in path:
                        node_info = {
                            'id': p['id'],
                            'name': p['name'],
                            'rate': p['rate'],
                            'count': p['count'],
                            'filename': p['filename'],
                            'line_number': p['line_number']
                        }
                        chain_info['nodes'].append(node_info)
                    
                    all_chains.append(chain_info)
                return
            
            # 按照子节点的rate从大到小排序
            successors.sort(key=lambda x: graph.nodes[x]['rate'], reverse=True)
            
            # 递归遍历每个子节点
            for succ in successors:
                # 获取子节点信息
                succ_data = graph.nodes[succ]
                node_info = {
                    'id': succ,
                    'name': succ_data['name'],
                    'rate': succ_data['rate'],
                    'count': succ_data['x'],
                    'filename': succ_data['filename'],
                    'line_number': succ_data['line_number']
                }
                
                # 递归搜索
                dfs(succ, path + [node_info], depth + 1)
        
        # 从根节点开始搜索
        root_data = graph.nodes[0]
        root_info = {
            'id': 0,
            'name': root_data['name'],
            'rate': root_data['rate'],
            'count': root_data['x'],
            'filename': root_data['filename'],
            'line_number': root_data['line_number']
        }
        
        # 开始深度优先搜索
        dfs(0, [root_info])
        
        # 按照调用链的平均rate从大到小排序
        all_chains.sort(key=lambda x: x['rate'], reverse=True)
        
        # 返回top n个调用链
        return all_chains[:top_n]
        

