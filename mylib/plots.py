
import matplotlib.pyplot as plt

def visualize_image(img, size_x, size_y):
    plt.figure(figsize = (size_x, size_y))
    plt.imshow(img, cmap='gray')
    plt.grid(False)
    plt.show()


def visualize_images(img_arr, label_arr, n_cols, n_rows):
    #print(f"num_cols:{n_cols}, num_rows:{n_rows}")
    if n_cols == 0 or n_rows == 0:
        return    
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows)) 
    
    index=0
    for row in range(0,n_rows):
        for col in range(0,n_cols):
            if n_cols == 1 and n_rows == 1:
                ax = axes
            elif n_cols == 1 or n_rows == 1:
                ax = axes[index]
            else:
                ax = axes[row][col]
            ax.axis('off')
            if index < len(img_arr):
                ax.imshow(img_arr[index], cmap='gray')
                ax.title.set_text(label_arr[index])
                ax.axis('off')
                
                bbox = ax.get_tightbbox(fig.canvas.get_renderer())
                x0, y0, width, height = bbox.transformed(fig.transFigure.inverted()).bounds
                # slightly increase the very tight bounds:
                xpad = 0.05 * width
                ypad = 0.05 * height
                fig.add_artist(plt.Rectangle((x0-xpad, y0-ypad), width+2*xpad, height+2*ypad, edgecolor='GRAY', linewidth=1, fill=False))
            index += 1

    #plt.suptitle(f"{act_index}: layer: {model.layers[act_index].name}  layer.output: {layer_outputs[act_index].name}  activation.shape: {activation.shape}")
    plt.show()
