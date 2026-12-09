import re
from datetime import datetime


class ReTool:
    def __init__(self):
        # self.virus_name_pattern = re.compile(r'.*([A])\/([A-Za-z_\-\.\'\s\/]+)\/([A-Za-z_\-\.\'\d\s]+)\/([\d_\-\s]+)(\|+([A-Za-z_\-\.\'\d\s]+))?')
        # self.virus_name_pattern = re.compile(r'.*([A])\/+([A-Za-z_\-\.\'\s\/]+)\/+([A-Za-z_\-\.\'\d\s]+)\/+([\d_\-\s]+)(\|+(.*))?')
        # self.virus_name_pattern = re.compile(r'.*([A])/+([A-Za-z_\-\.\'\s]+)/+([A-Za-z_\-\.\'\d\s/]+)/+([\d_\-\s]+)(\|+(.*))?')
        # 注意！！！HA数据中，病毒名后跟`|传代信息`，但是HI数据中的病毒的传代信息在单独的列中，不以这种格式呈现，因此`|传代信息`在正则中用?修饰
        self.virus_name_pattern = re.compile(r'.*([A])/+([A-Za-z_\-\.\'\s&]+)/+([A-Za-z_\-\.\'\d\s/\(\)]+)/+([\d_\-\s]+)(\|+(.*))?')
        self.no_digit_pattern = re.compile(r'\D')
        self.ph_pattern = re.compile(r'.*\|(.*)')
    
    def get_virus_info(self, virus_name, loc):
        match = re.match(self.virus_name_pattern, virus_name)
        if match:
            extracted = match.groups()
            ret = extracted[loc] if loc != 3 else self.align_year(virus_name, extracted[loc])
            return ''.join(ret.lower().split()) if ret != None else ""
        else:
            raise Exception(virus_name + " has virus name errrr!!!")
        
    def get_ph_info(self, virus_name):
        match = re.match(self.ph_pattern, virus_name)
        if match:
            extracted = match.groups()
            ret = extracted[0] if extracted[0] !=None else ""
            return ''.join(ret.lower().split()) if ret != None else ""
        else: 
            raise Exception(virus_name + "'s ph information is errr!!!")
    def align_year(self, virus_name, origin_year):
        origin_year = re.sub(self.no_digit_pattern, "", origin_year)
        if len(origin_year) == 3:
            raise Exception(virus_name + "'s year is " + origin_year + ", which is not correct!!!")
        if len(origin_year) == 2:
            origin_year = ("19" if int("20" + origin_year) > datetime.now().year else "20") + origin_year
        return origin_year
    
def get_ph_type_dict():
    raise NotImplementedError('传代类型映射尚未实现')
