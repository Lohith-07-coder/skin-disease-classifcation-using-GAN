import json

with open('colab_skin_gan_ex.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Remove the 4 duplicate cells at the end
nb['cells'] = nb['cells'][:-4]

# 2. Update the Google Drive cell to use the correct variable names
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        
        # 3. Update 'return generator' to 'return generator, discriminator'
        if 'def train_cgan' in source:
            for i in range(len(cell['source'])):
                if cell['source'][i].strip() == 'return generator':
                    cell['source'][i] = cell['source'][i].replace('return generator', 'return generator, discriminator')
                    
        # 4. Update the execution call
        if 'trained_generator = train_cgan(cgan_loader)' in source:
            for i in range(len(cell['source'])):
                if 'trained_generator = train_cgan(cgan_loader)' in cell['source'][i]:
                    cell['source'][i] = cell['source'][i].replace('trained_generator = train_cgan(cgan_loader)', 'trained_generator, trained_discriminator = train_cgan(cgan_loader)')
                    
        # 2. Update Google Drive code
        if 'torch.save(generator.state_dict()' in source:
            for i in range(len(cell['source'])):
                if 'torch.save(generator.state_dict()' in cell['source'][i]:
                    cell['source'][i] = cell['source'][i].replace('generator.state_dict()', 'trained_generator.state_dict()')
                if 'torch.save(discriminator.state_dict()' in cell['source'][i]:
                    cell['source'][i] = cell['source'][i].replace('discriminator.state_dict()', 'trained_discriminator.state_dict()')

with open('colab_skin_gan_ex.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Patch applied successfully.")
