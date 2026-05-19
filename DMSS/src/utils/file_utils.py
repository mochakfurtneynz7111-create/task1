import pickle
import h5py
from os.path import join as j_
import numpy as np
import pandas as pd
import pdb
import os
import shutil

def save_pkl(filename, save_object):
    """
    安全地保存pickle文件，防止数据截断
    """
    # 先保存到临时文件
    temp_filename = filename + '.tmp'
    
    try:
        with open(temp_filename, 'wb') as f:
            pickle.dump(save_object, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()  # 强制刷新缓冲区
            os.fsync(f.fileno())  # 确保数据写入磁盘
        
        # 原子性地移动文件（替换原文件）
        shutil.move(temp_filename, filename)
        
    except Exception as e:
        # 如果出错，删除临时文件
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        raise e

def load_pkl(filename):
    loader = open(filename,'rb')
    file = pickle.load(loader)
    loader.close()
    return file

def save_hdf5(output_path, asset_dict, attr_dict= None, mode='a'):
    file = h5py.File(output_path, mode)
    for key, val in asset_dict.items():
        data_shape = val.shape
        if key not in file:
            data_type = val.dtype
            if data_type == np.object_: data_type = h5py.string_dtype(encoding='utf-8')
            chunk_shape = (1, ) + data_shape[1:]
            maxshape = (None, ) + data_shape[1:]

            try:
                dset = file.create_dataset(key, shape=data_shape, maxshape=maxshape, chunks=chunk_shape, dtype=data_type)
                dset[:] = val
                if attr_dict is not None:
                    if key in attr_dict.keys():
                        for attr_key, attr_val in attr_dict[key].items():
                            dset.attrs[attr_key] = attr_val
            except:
                 print(f"Error encoding {key} of dtype {data_type} into hdf5")
        else:
            dset = file[key]
            dset.resize(len(dset) + data_shape[0], axis=0)
            dset[-data_shape[0]:] = val
    file.close()
    return output_path