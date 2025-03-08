# to record the data of the experiment
import os
import time
import json

class Recorder(object):
    """
    A class to record the data of the experiment.
    The data will be saved in a json file.
    """
    def __init__(self, saved_path):
        self.saved_path = saved_path
        self.item_list = [  ]
        self.description = ""
    
    def add_item(self, name, value, annotation=""):
        """
        Add an item to the record.
        The item is a dictionary with keys: (name, value, annotation)
        """
        self.item_list.append({"name": name, "value": value, "annotation": annotation})
    
    def add_description(self, description):
        """
        Add a description to the record.
        The description will be saved in the json file.
        """
        self.description = description
    
    def save(self):
        current_time = time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time()))
        file_name = os.path.join(self.saved_path, current_time + ".json")

        if not os.path.exists(self.saved_path):
            os.makedirs(self.saved_path)

        with open(file_name, "w") as f:
            json.dump({"description": self.description, "items": self.item_list}, f, indent=4)
        print("Record saved to", file_name)
        return
