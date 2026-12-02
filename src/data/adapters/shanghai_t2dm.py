import os
import glob

def get_shanghai_t2dm_files(data_dir: str):
    return glob.glob(os.path.join(data_dir, "*.xls*"))

class ShanghaiT2DMAdapter:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.files = get_shanghai_t2dm_files(data_dir)
        
    def load(self):
        # TODO: Use pandas to read all excel files
        # Extract patient_id from the filename (e.g. 2000_0_20201230.xlsx -> 2000)
        # Parse timestamp from Date and Time columns
        # Rename glucose column to 'glucose'
        pass

    def validate(self):
        # TODO: Implement FR-DATA-002 (check missing columns, numeric types)
        pass

    def normalize(self):
        # TODO: Ensure output is a unified DataFrame with columns:
        # ['patient_id', 'timestamp', 'glucose']
        pass
