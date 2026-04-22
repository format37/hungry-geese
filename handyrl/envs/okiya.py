import numpy as np
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw
# from IPython.display import Image as display_image
# import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..environment import BaseEnvironment

class Conv(nn.Module):
    def __init__(self, filters0, filters1, kernel_size, bn, bias=True):
        super().__init__()
        if bn:
            bias = False
        self.conv = nn.Conv2d(
            filters0, filters1, kernel_size,
            stride=1, padding=kernel_size//2, bias=bias
        )
        self.bn = nn.BatchNorm2d(filters1) if bn else None

    def forward(self, x):
        h = self.conv(x)
        if self.bn is not None:
            h = self.bn(h)
        return h


class Head(nn.Module):
    def __init__(self, input_size, out_filters, outputs):
        super().__init__()

        self.board_size = input_size[1] * input_size[2]
        self.out_filters = out_filters

        self.conv = Conv(input_size[0], out_filters, 1, bn=False)
        self.activation = nn.LeakyReLU(0.1)
        self.fc = nn.Linear(self.board_size * out_filters, outputs, bias=False)

    def forward(self, x):
        h = self.activation(self.conv(x))
        h = self.fc(h.view(-1, self.board_size * self.out_filters))
        return h

class SimpleConv2dModel(nn.Module):
    def __init__(self):
        super().__init__()
        #layers, filters = 11, 1
        
        # torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, 
        # padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', 
        # device=None, dtype=None)
        # non-square kernels and unequal stride and with padding
        # m = nn.Conv2d(16, 33, (3, 5), stride=(2, 1), padding=(4, 2))
        self.conv = nn.Conv2d(1, 1, (11, 16), stride=1, padding=1)
        self.blocks = nn.ModuleList([Conv(1, 1, 16, bn=True) for _ in range(11)])
        self.head_p = Head((1, 11, 16), 2, 16)
        self.head_v = Head((1, 11, 16), 1, 1)

    def forward(self, x, hidden=None):
        h = F.relu(self.conv(x))
        for block in self.blocks:
            h = F.relu(block(h))
        h_p = self.head_p(h)
        h_v = self.head_v(h)

        return {'policy': h_p, 'value': torch.tanh(h_v)}

class Environment(BaseEnvironment):
    
    def __init__(self, args={}):
        
        #self.obs = np.zeros([11,16], dtype=np.float64)
        self.obs = np.zeros([11,16])
        ########
        # Observation
        # 
        # 0:'Rising sun',
        # 1:'Tanzaku',
        # 2:'Bird',
        # 3:'Rain clouds',
        # 4:'Maple leaves',
        # 5:'Cherry tree',
        # 6:'Pine tree',
        # 7:'Iris',
        # 8:'Player 0',
        # 9:'Player 1',
        # 10:'Opponent last action',
        # 
        # Defined a 10 layers of game field
        # Each layer have 16 tiles
        # If tile [0] in a layer [0] is set to 1, then tile [0] have 'Rising sun'
        # If tile [0] in a layer [4] is set to 1, then tile [0] have 'Maple leaves' also
        # 16-cell format used for game field human-friendly representation
        ########
        
        # Fill by the 1-16
        self.tile_map = []
        for a in range(4):
            for b in range(4,8):
                self.tile_map.append([a,b])
        state = np.array([i for i in range(16)])
        self.obs_unzip(state)
        
        self.verbose = True

        self.done = False
        self.reward = [0,0]
        
        self.win_combinations = np.array([
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # row 0
            [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], # row 1
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], # row 2
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], # row 3
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], # col 0
            [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], # col 1
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0], # col 2
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], # col 3
            [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], # quad 0
            [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], # quad 1
            [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], # quad 2
            [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], # quad 3
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], # quad 4
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0], # quad 5
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], # quad 6
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0], # quad 7
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1], # quad 8
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], # dia 0
            [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0], # dia 1
        ])


    def reset(self, args={}):
        self.obs = np.zeros([11,16])
        state = np.array([i for i in range(16)])
        np.random.shuffle(state)
        self.obs_unzip(state)

        
    def action_sample(self):
        action = np.random.rand(16)
        return action
    
        
    def play(self, action, player):        
        
        # Normalize action
        #action[action.argmax()] = 1
        #action[action != action.max()] = 0
        action_array = np.zeros(16)
        action_array[action] = 1
        action = action_array
        
        # Define, which player's turn
        player_layer = player + 8
        
        ### Errors cases
        description = '0: Step to several cells at once'
        if np.sum(action)>1:
            self.reward[player] -= 0.1
            self.done = 1
            if self.verbose:
                print(description)
        
        description = '1: Step to the busy cell'
        busy_cell_test = np.max(action + self.obs[8] + self.obs[9])<2
        if not busy_cell_test:
            self.reward[player] -= 0.1
            self.done = 1
            if self.verbose:
                print(description, np.where(action==1)[0][0])
        
        description = '2: New tail have no relation with pervious'
        if np.max(self.obs[10])>0:
            index = np.where(self.obs[10]==1)[0][0]
            index = self.obs_zip()[index]
            opponent_turn_signs = self.tile_map[index]
            index = np.where(action==1)[0][0]
            index = self.obs_zip()[index]
            action_signs = self.tile_map[index]
            sign_a_relation = action_signs[0] in opponent_turn_signs
            sign_b_relation = action_signs[1] in opponent_turn_signs
            if sign_a_relation == False and sign_b_relation == False:
                self.reward[player] -= 0.1
                self.done = 1
                if self.verbose:
                    print(description, np.where(action==1)[0][0])
                    
        description = '3: Step into the forbidden zone at the start of the game'
        if np.max(self.obs[10])==0:
            forbiden = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
            if np.max(action+forbiden)>1:
                self.reward[player] -= 0.1
                self.done = 1
                if self.verbose:
                    print(description, np.where(action==1)[0][0])            
        
        ### Win check
        if self.reward[player]>=0:
            description = 'Player '+str(1 if player_layer==8 else 2)+' wins'
            for combination in self.win_combinations:
                if self.comb_in_win(self.obs[player_layer]*combination):
                    self.reward[player] += 1
                    self.done = 1
                    if self.verbose:
                        print(description)
                        print(combination)
                    break
            
        # Set opponent last action
        self.obs[10] = action
        
        # Append Player's tile on to game field
        if busy_cell_test:            
            self.obs[player_layer] += action        
        
        #return reward, done

    def terminal(self):
        return self.done

    def players(self):
        return [0, 1]  # player id

    def turn(self):
        return 1 if np.sum(self.obs[8])>np.sum(self.obs[9]) else 0

    def reward(self):
        return {0: self.reward[0], 1: self.reward[1]}  # {player_id: reward}

    def outcome(self):
        player_0 = 0
        player_1 = 0
        if self.reward[0]>0:
            player_0 = 1
        if self.reward[0]<0:
            player_0 = -1
        if self.reward[1]>0:
            player_1 = 1
        if self.reward[1]<0:
            player_1 = -1

        return {0: player_0, 1: player_1}  # {player_id: reward}

    def legal_actions(self, player):
        actions = []
        for i in range(16):
            if self.obs[player+8][i]==0:
                actions.append(i)
        return actions

    def comb_in_win(self, a):
        for i in range(len(self.win_combinations)):
            if np.array_equal(a, self.win_combinations[i]):
                return True
        return False     
    
    
    def obs_zip(self): # 8-layer -> 16-cell format
        tiles_human_view = []
        # step thru all cells
        for cell in range(16):
            cell_values = []
            # step thru all levels
            for layer in range(0,len(self.obs)-3):
                if self.obs[layer][cell]:
                    cell_values.append(layer)
            for tile in range(len(self.tile_map)):
                if self.tile_map[tile] == cell_values:
                    tiles_human_view.append(tile)
        return np.array(tiles_human_view)
    
    
    def obs_unzip(self, tiles): # 16-cell -> 8-layer format
        i = 0
        for tile in tiles:            
            a = self.tile_map[tile][0]
            b = self.tile_map[tile][1]
            self.obs[a][i] = 1
            self.obs[b][i] = 1
            i += 1
    
    
    def render(self, draw_numbers = True, hi_res = True, draw_player_tiles = True):
        tiles_reshaped = self.obs_zip().reshape([4,4])
        if self.verbose:
            print(tiles_reshaped)
        if draw_player_tiles:
            p1_reshaped = self.obs[8].reshape([4,4])
            p2_reshaped = self.obs[9].reshape([4,4])
            for row in range(4):
                for col in range(4):
                    if p1_reshaped[row][col]:
                        tiles_reshaped[row][col] = 16
                    elif p2_reshaped[row][col]:
                        tiles_reshaped[row][col] = 17
        i = 0
        tile_row = None
        for row in range(4):
            for col in range(4):
                tile_id = str(int(tiles_reshaped[row][col]))

                if hi_res:
                    filename = 'higardentile'+tile_id+'.png'
                    im = Image.open('images/'+filename)
                    im = im.resize((464,464), Image.ANTIALIAS)
                    number_size = 320
                else:
                    filename = 'lowgardentile'+tile_id+'.png'
                    im = Image.open('images/'+filename)
                    im = im.resize((115,115), Image.ANTIALIAS)
                    number_size = 80

                if draw_numbers:
                    if tile_id == '16':
                        tile_id = 'P0'
                    elif tile_id == '17':
                        tile_id = 'P1'
                    im = self.draw_text(tile_id, number_size, (50, 255, 50), im)

                if col == 0:
                    tile = np.array(im)
                else:
                    tile_r = np.array(im)
                    tile = np.concatenate((tile, tile_r), axis=1)
                i += 1
            if row == 0:
                tile_row = tile
            else:
                tile_row = np.concatenate((tile_row, tile), axis=0)

        im = Image.fromarray(tile_row)
        img_path = 'images/tiles.png'
        im.save(img_path)        
        return img_path
    
    def draw_text(self, text, font_size, color, img):
        font = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeMono.ttf", font_size, encoding="unic")
        draw = ImageDraw.Draw(img)
        w, h = draw.textsize(text, font)
        draw.text(((img.width - w) / 2, (img.height - h) / 2), text, color, font)
        return img

    def observation(self, player=None):
        return np.array([self.obs])  # this array will be fed to neural network

    def net(self):
        return SimpleConv2dModel()

if __name__ == '__main__':
    e = Environment()
    for _ in range(100):
        e.reset()
        while not e.terminal():
            print(e)
            actions = e.legal_actions()
            print([e.action2str(a) for a in actions])
            e.play(random.choice(actions))
        print(e)
        print(e.outcome())
